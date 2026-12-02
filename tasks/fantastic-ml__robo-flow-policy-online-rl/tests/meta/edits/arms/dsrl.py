"""DSRL (Wagenmaker et al., "Steering Your Diffusion Policy with Latent Space Reinforcement Learning",
CoRL 2025, arXiv 2506.15799) as implemented in the OGPO codebase (simchowitzlabpublic/OGPO_public@0b3be413,
ogpo/agents/dsrl.py DSRLBestOfNAgent + ogpo/runners/dsrl_runner.py), the implementation and Robomimic
settings the QF3 paper used for its DSRL baseline. Reference code of the method: ajwagen/dsrl@8d21b9cf.

The pretrained flow stays frozen; a SAC agent (10-critic ensemble, UTD from the script) acts in its
initial-noise space with a tanh-squashed Gaussian noise actor bounded by action_magnitude (full-chunk
noise). Hyper-parameters: the authors' per-task scripts scripts/dsrl/{square,toolhang,transport}.sh.
Deployed policy: the frozen flow started from the noise actor's deterministic output
(action_magnitude * tanh(mean)) -- a noise head in the menu.
Harness deviations: the shared pretrained flow replaces the script's own BC phase; online steps = the
budget; no in-loop evaluation; the deterministic noise actor is evaluated (the codebase evaluates
sample_actions with a sampled noise; its deterministic=True branch cannot even be traced, since
sample_actions is jitted without static argnames). DSRLBestOfNAgent builds the noise actor and the
BC flow from the same actor_hidden_dims, so the noise actor takes the base flow's widths (tool_hang
5 x 512; the toolhang script's actor_hidden_dims variable is never passed to main.py, so the codebase
runs its default 4 x 512 there). Each setting's discount and chunk come from the harness.
Sampler: deploy_dsrl deploys with DSRL's own unclipped Euler sampler (compute_flow_actions,
clip_intermediate=False).
"""
from ogpo_alg.dsrl import DSRLBestOfNAgent        # the editable DSRL agent and loop (OGPO_public/ogpo_alg/)
from ogpo_alg.dsrl_runner import run_dsrl_online_rl
from ogpo_bridge import make_agent, run_online, deploy_dsrl

SCRIPT_ARGS = {'square': {'agent.action_magnitude': '1.0',
            'agent.best_of_n': '1',
            'agent.clip_grad_norm': '1.0',
            'agent.discount': '0.99',
            'agent.flow_steps': '10',
            'agent.ft_flow_steps': '10',
            'agent.horizon_length': '4',
            'agent.noise_chunk_length': '-1',
            'agent.num_qs': '10',
            'agent.q_agg': 'mean',
            'agent.tau': '0.05',
            'agent.time_embedding': 'sinusoidal',
            'agent.time_embedding_dim': '32',
            'bc.clip_bc': 'true',
            'bc.clip_bc_threshold': '0.45',
            'buffer.offline_ratio': '0.0',
            'buffer.start_training': '10000',
            'buffer.utd_online': '4',
            'buffer.utd_warmup': '1',
            'env.name': 'square-mh-low_dim',
            'env.sparse': 'false',
            'success_buffer.use_success_buffer': 'false',
            'training.bc_only': 'false',
            'training.bc_pi_steps': '500000',
            'training.bc_refine_steps': '0',
            'training.calql_steps': '0',
            'training.force_jax_sync': 'true',
            'training.gpu_mode': 'single',
            'training.online_steps': '2000000',
            'training.q_warmup_steps': '0'},
 'toolhang': {'agent.action_magnitude': '1.5',
              'agent.best_of_n': '1',
              'agent.clip_grad_norm': '1.0',
              'agent.discount': '0.999',
              'agent.flow_steps': '10',
              'agent.ft_flow_steps': '10',
              'agent.horizon_length': '8',
              'agent.noise_chunk_length': '-1',
              'agent.num_qs': '10',
              'agent.q_agg': 'mean',
              'agent.tau': '0.05',
              'agent.time_embedding': 'sinusoidal',
              'agent.time_embedding_dim': '32',
              'bc.clip_bc': 'true',
              'buffer.offline_ratio': '0.0',
              'buffer.start_training': '40000',
              'buffer.utd_online': '4',
              'buffer.utd_warmup': '1',
              'env.name': 'tool_hang-ph-low_dim',
              'env.sparse': 'false',
              'success_buffer.use_success_buffer': 'false',
              'training.bc_only': 'false',
              'training.bc_pi_steps': '500000',
              'training.bc_refine_steps': '0',
              'training.calql_steps': '0',
              'training.gpu_mode': 'single',
              'training.online_steps': '4000000',
              'training.q_warmup_steps': '0'},
 'transport': {'agent.action_magnitude': '1.5',
               'agent.best_of_n': '1',
               'agent.clip_grad_norm': '1.0',
               'agent.discount': '0.999',
               'agent.flow_steps': '10',
               'agent.ft_flow_steps': '10',
               'agent.horizon_length': '8',
               'agent.noise_chunk_length': '-1',
               'agent.num_qs': '10',
               'agent.q_agg': 'mean',
               'agent.tau': '0.005',
               'agent.time_embedding': 'sinusoidal',
               'agent.time_embedding_dim': '32',
               'bc.clip_bc': 'false',
               'buffer.offline_ratio': '0.0',
               'buffer.start_training': '10000',
               'buffer.utd_online': '20',
               'buffer.utd_warmup': '1',
               'env.name': 'transport-mh-low_dim',
               'env.sparse': 'false',
               'success_buffer.use_success_buffer': 'false',
               'training.bc_only': 'false',
               'training.bc_pi_steps': '1000000',
               'training.bc_refine_steps': '0',
               'training.calql_steps': '0',
               'training.gpu_mode': 'single',
               'training.online_steps': '6000000',
               'training.q_warmup_steps': '0'}}
SCRIPT_FOR = {"tool_hang": "toolhang", "transport": "transport"}   # any other setting: the Square script
DEPLOY_EVERY = 25000


def run(api):
    cfg, agent = make_agent(api, "dsrl", SCRIPT_ARGS[SCRIPT_FOR.get(api.setting_name, "square")], agent_cls=DSRLBestOfNAgent)
    api.deploy(api.base_flow())

    def on_step(agent, i):
        if i % DEPLOY_EVERY == 0:
            deploy_dsrl(api, agent)

    agent = run_online(api, agent, cfg, "dsrl", on_step, runner=run_dsrl_online_rl)
    deploy_dsrl(api, agent)
