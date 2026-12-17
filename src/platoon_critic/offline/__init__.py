"""Offline critic training: a critic alone, trained on the outcomes of trajectories other policies left behind, with
no policy served or trained.  ``platoon-critic train <config>`` runs it.

``harbor`` finds the rollouts and reads their rewards; ``atif`` reads a rollout's trajectory as chat messages;
``render`` renders them with the renderer's ``build_supervised_example``, and turns the reward into value targets with
:mod:`platoon_critic.gae`; ``train`` is the training loop, on the critic's server (:mod:`platoon_critic.critic`); and
``config`` holds the options.
"""
