import importlib
import inspect


def build_model(config, **kwargs):
    model_name = "MSVM_UNet"
    config.do_deeps = 0
    config.model_id = 115

    mod = importlib.import_module(f".{model_name}", __name__)

    model_class = getattr(mod, model_name, None)
    if model_class is None:
        for attr in dir(mod):
            if attr.lower() == model_name.lower() or attr.lower() == model_name.lower().replace('_', ''):
                model_class = getattr(mod, attr)
                break
        if model_class is None:
            raise AttributeError(f"Class '{model_name}' not found in module {mod.__name__}")

    sig = inspect.signature(model_class.__init__)
    model_args = {}

    for k, v in kwargs.items():
        if k in sig.parameters:
            model_args[k] = v

    config_attrs = {
        'num_classes': config.num_classes,
        'input_channel': config.input_channel,
        'img_size': config.img_size,
        'do_deeps': getattr(config, 'do_deeps', 0),
        'deep_supervision': getattr(config, 'do_deeps', 0),
        'model_id': getattr(config, 'model_id', None),
        'n_classes': config.num_classes,
        'in_chans': config.input_channel,
        'num_input_channels': config.input_channel,
    }

    def build_args_dict(param_name, config_attrs, module):
        safe_args = {}
        target_class_name = None
        if param_name == 'encoder_args':
            target_class_name = f"{model_name}Encoder"
        elif param_name == 'decoder_args':
            target_class_name = f"{model_name}Decoder"
        elif param_name.endswith('_args'):
            base = param_name[:-5]
            target_class_name = f"{model_name}{base.capitalize()}"

        if target_class_name:
            target_class = getattr(module, target_class_name, None)
            if target_class and hasattr(target_class, '__init__'):
                target_sig = inspect.signature(target_class.__init__)
                for k, v in config_attrs.items():
                    if k in target_sig.parameters:
                        safe_args[k] = v

        if not safe_args:
            safe_args = {k: v for k, v in config_attrs.items() if v is not None}

        return safe_args

    # Fill required constructor parameters from the run configuration.
    for param_name, param in sig.parameters.items():
        if param_name == 'self':
            continue
        if param_name in model_args:
            continue
        if param.default is not inspect.Parameter.empty:
            continue

        print(f"Info: Supplying value for required parameter '{param_name}'")

        if param_name.endswith('_args'):
            model_args[param_name] = build_args_dict(param_name, config_attrs, mod)
        elif param_name in config_attrs:
            model_args[param_name] = config_attrs[param_name]
        else:
            model_args[param_name] = None

    return model_class(**model_args)
