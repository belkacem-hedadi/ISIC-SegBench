def build_model(config, input_channel=3, num_classes=1):
    from .MUCM_Net import mucm_net

    config.do_deeps = 0
    config.model_id = 91
    return mucm_net(input_channel=input_channel, num_classes=num_classes)
