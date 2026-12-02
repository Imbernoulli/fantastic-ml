"""bc_init: no RL. The pretrained flow policy is deployed unchanged (the null)."""


DECODER = {}                     # per-setting deploy decoder, picked on validation states (decoder study); {} = own sampler


def run(api):
    api.deploy(api.base_flow(), **DECODER.get(api.setting_name, {}))
