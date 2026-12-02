"""Proximal Policy Optimization (Schulman et al., 2017) with a Gaussian MLP actor and an MLP critic.

Components: running observation normalization, a Gaussian policy with a state-independent learnable standard
deviation, rollout storage with shuffled mini-batches, generalized advantage estimation with bootstrapping on
time-outs, the clipped surrogate objective, a clipped value loss, an entropy bonus, and a learning rate adapted to
the KL divergence between the rollout policy and the updated policy.
"""

from __future__ import annotations

from itertools import chain

import torch
import torch.nn as nn
from torch.distributions import Normal


class MLP(nn.Sequential):
    """Linear layers with an activation after every hidden layer and a linear output layer."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        activation = nn.ELU()
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dims[0]), activation]
        for i in range(len(hidden_dims) - 1):
            layers += [nn.Linear(hidden_dims[i], hidden_dims[i + 1]), activation]
        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        for idx, layer in enumerate(layers):
            self.add_module(f"{idx}", layer)


class EmpiricalNormalization(nn.Module):
    """Normalizes inputs by a running mean and standard deviation over all samples seen so far."""

    def __init__(self, dim: int, eps: float = 1e-2) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("_mean", torch.zeros(dim).unsqueeze(0))
        self.register_buffer("_var", torch.ones(dim).unsqueeze(0))
        self.register_buffer("_std", torch.ones(dim).unsqueeze(0))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if not self.training:
            return
        count_x = torch.tensor(x.shape[0], dtype=self.count.dtype, device=self.count.device)
        var_x = torch.var(x, dim=0, unbiased=False, keepdim=True)
        mean_x = torch.mean(x, dim=0, keepdim=True)
        self.count += count_x
        rate = count_x / self.count
        delta_mean = mean_x - self._mean
        self._mean += rate * delta_mean
        self._var += rate * (var_x - self._var + delta_mean * (mean_x - self._mean))
        self._std = torch.sqrt(self._var)


class GaussianActor(nn.Module):
    """Normalized observations -> MLP -> mean of a diagonal Gaussian; the standard deviation is a parameter."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: tuple[int, ...], init_std: float = 1.0,
                 std_range: tuple[float, float] = (1e-6, 1e6)) -> None:
        super().__init__()
        self.obs_normalizer = EmpiricalNormalization(obs_dim)
        self.mlp = MLP(obs_dim, action_dim, hidden_dims)
        self.std_param = nn.Parameter(init_std * torch.ones(action_dim))
        self.std_range = (max(std_range[0], 1e-6), std_range[1])

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs))

    def distribution(self, obs: torch.Tensor) -> Normal:
        std = self.std_param.clamp(self.std_range[0], self.std_range[1])
        return Normal(self.mean(obs), std, validate_args=False)

    def update_normalization(self, obs: torch.Tensor) -> None:
        self.obs_normalizer.update(obs)


class Critic(nn.Module):
    """Normalized observations -> MLP -> state value [B, 1]."""

    def __init__(self, obs_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        self.obs_normalizer = EmpiricalNormalization(obs_dim)
        self.mlp = MLP(obs_dim, 1, hidden_dims)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs))

    def update_normalization(self, obs: torch.Tensor) -> None:
        self.obs_normalizer.update(obs)


def gaussian_kl(old_mean, old_std, new_mean, new_std) -> torch.Tensor:
    """KL(old || new) of diagonal Gaussians, summed over the last dimension."""
    old = Normal(old_mean, old_std, validate_args=False)
    new = Normal(new_mean, new_std, validate_args=False)
    return torch.distributions.kl_divergence(old, new).sum(dim=-1)


class RolloutStorage:
    """Fixed-size buffers for ``num_steps`` transitions of ``num_envs`` environments."""

    def __init__(self, num_envs: int, num_steps: int, actor_obs_dim: int, critic_obs_dim: int, action_dim: int,
                 device: str) -> None:
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.device = device
        shape = (num_steps, num_envs)
        self.actor_obs = torch.zeros(*shape, actor_obs_dim, device=device)
        self.critic_obs = torch.zeros(*shape, critic_obs_dim, device=device)
        self.actions = torch.zeros(*shape, action_dim, device=device)
        self.rewards = torch.zeros(*shape, 1, device=device)
        self.dones = torch.zeros(*shape, 1, device=device).byte()
        self.values = torch.zeros(*shape, 1, device=device)
        self.actions_log_prob = torch.zeros(*shape, 1, device=device)
        self.mu = torch.zeros(*shape, action_dim, device=device)
        self.sigma = torch.zeros(*shape, action_dim, device=device)
        self.returns = torch.zeros(*shape, 1, device=device)
        self.advantages = torch.zeros(*shape, 1, device=device)
        self.step = 0

    def add(self, t: dict[str, torch.Tensor]) -> None:
        if self.step >= self.num_steps:
            raise OverflowError("rollout buffer overflow: call clear() before adding new transitions")
        i = self.step
        self.actor_obs[i].copy_(t["actor_obs"])
        self.critic_obs[i].copy_(t["critic_obs"])
        self.actions[i].copy_(t["actions"])
        self.rewards[i].copy_(t["rewards"].view(-1, 1))
        self.dones[i].copy_(t["dones"].view(-1, 1))
        self.values[i].copy_(t["values"])
        self.actions_log_prob[i].copy_(t["actions_log_prob"].view(-1, 1))
        self.mu[i].copy_(t["mu"])
        self.sigma[i].copy_(t["sigma"])
        self.step += 1

    def clear(self) -> None:
        self.step = 0

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int):
        batch_size = self.num_envs * self.num_steps
        indices = torch.randperm(batch_size, requires_grad=False, device=self.device)
        actor_obs = self.actor_obs.flatten(0, 1)
        critic_obs = self.critic_obs.flatten(0, 1)
        actions = self.actions.flatten(0, 1)
        values = self.values.flatten(0, 1)
        returns = self.returns.flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
        advantages = self.advantages.flatten(0, 1)
        old_mu = self.mu.flatten(0, 1)
        old_sigma = self.sigma.flatten(0, 1)
        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                idx = indices[i * batch_size // num_mini_batches:(i + 1) * batch_size // num_mini_batches]
                yield (actor_obs[idx], critic_obs[idx], actions[idx], values[idx], advantages[idx], returns[idx],
                       old_actions_log_prob[idx], old_mu[idx], old_sigma[idx])


class PPO:
    def __init__(
        self,
        actor: GaussianActor,
        critic: Critic,
        storage: RolloutStorage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.005,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.storage = storage
        self.optimizer = torch.optim.Adam(
            list(dict.fromkeys(chain(self.actor.parameters(), self.critic.parameters()))), lr=learning_rate
        )
        self.transition: dict[str, torch.Tensor] = {}
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

    def train_mode(self) -> None:
        self.actor.train()
        self.critic.train()

    def act(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor) -> torch.Tensor:
        dist = self.actor.distribution(actor_obs)
        actions = dist.sample()
        t = self.transition
        t["actions"] = actions.detach()
        t["values"] = self.critic(critic_obs).detach()
        t["actions_log_prob"] = dist.log_prob(actions).sum(dim=-1).detach()
        t["mu"] = dist.mean.detach()
        t["sigma"] = dist.stddev.detach()
        t["actor_obs"] = actor_obs
        t["critic_obs"] = critic_obs
        return t["actions"]

    def process_env_step(self, rewards: torch.Tensor, dones: torch.Tensor, time_outs: torch.Tensor | None) -> None:
        t = self.transition
        t["rewards"] = rewards.clone()
        t["dones"] = dones
        # Bootstrap on time-outs: the episode was cut, not failed, so add the discounted value of the last state.
        if time_outs is not None:
            t["rewards"] += self.gamma * torch.squeeze(t["values"] * time_outs.unsqueeze(1).to(self.device), 1)
        self.storage.add(t)
        self.transition = {}

    def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
        st = self.storage
        last_values = self.critic(last_critic_obs).detach()
        advantage = 0
        for step in reversed(range(st.num_steps)):
            next_values = last_values if step == st.num_steps - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            st.returns[step] = advantage + st.values[step]
        st.advantages = st.returns - st.values
        st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    def update(self) -> dict[str, float]:
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for (actor_obs, critic_obs, actions, old_values, advantages, returns, old_log_prob,
             old_mu, old_sigma) in generator:
            dist = self.actor.distribution(actor_obs)
            actions_log_prob = dist.log_prob(actions).sum(dim=-1)
            values = self.critic(critic_obs)
            entropy = dist.entropy().sum(dim=-1)

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl_mean = torch.mean(gaussian_kl(old_mu, old_sigma, dist.mean, dist.stddev))
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for group in self.optimizer.param_groups:
                        group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob - old_log_prob.squeeze(-1))
            surrogate = -advantages.squeeze(-1) * ratio
            surrogate_clipped = -advantages.squeeze(-1) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                       1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = old_values + (values - old_values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - returns).pow(2)
                value_losses_clipped = (value_clipped - returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()

        # The normalizers learn from the whole rollout after the gradient steps.
        self.actor.update_normalization(self.storage.actor_obs.flatten(0, 1))
        self.critic.update_normalization(self.storage.critic_obs.flatten(0, 1))

        num_updates = self.num_learning_epochs * self.num_mini_batches
        self.storage.clear()
        return {
            "value_loss": mean_value_loss / num_updates,
            "surrogate_loss": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy / num_updates,
        }
