def build_model(config, input_channel=3, num_classes=1):
    from .U_Net import U_Net

    config.do_deeps = 0
    config.model_id = 1
    return U_Net(input_channel=input_channel, num_classes=num_classes)
