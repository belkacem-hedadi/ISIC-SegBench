def build_model(config, input_channel=3, num_classes=1):
    from .CFM_UNet import cfm_unet

    config.do_deeps = 0
    config.model_id = 107
    return cfm_unet(input_channel=input_channel, num_classes=num_classes)
