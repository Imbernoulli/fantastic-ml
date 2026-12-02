"""Read-only components for the editable method (r2_method.py).

  r2lib.data      the prior trajectories as the reference codebase's dataset objects
  r2lib.opal      trajectory-skill (OPAL VAE) pretraining on the prior data
  r2lib.hilp      HILP representation + skill-policy pretraining on the prior data
  r2lib.emp       offline empowerment estimator pretraining (and its batched evaluation)
  r2lib.deploy    pure-JAX act functions for api.deploy (flat SAC actor, skill hierarchies)

Every routine here is a port of a released implementation; the source and commit are in each
module's docstring. None of them touches the online environment.
"""
import gym_lib as _gym_lib

_gym_lib.set_gym_env("singletask")   # the reference codebase's gymnasium branch
