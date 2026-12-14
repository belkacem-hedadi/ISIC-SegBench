def build_model(config, input_channel=3, num_classes=1):
    from .MedVKAN import medvkan

    config.do_deeps = 0
    config.model_id = 114
    return medvkan(input_channel=input_channel, num_classes=num_classes)
