# File: SegDT/registery.py

class Registry:
    def __init__(self, name: str):
        self._name = name
        self._module_dict = {}

    def register_module(self, name=None):
        def wrap(module):
            module_name = name if name is not None else module.__name__
            if module_name in self._module_dict:
                print(f"[Registry] {module_name} is already registered in {self._name}, skipping...")
                return module
            self._module_dict[module_name] = module
            print(f"[Registry] Registered {module_name} in {self._name}")
            return module
        return wrap

    def get(self, name: str):
        if name not in self._module_dict:
            raise KeyError(f"{name} is not registered in {self._name}")
        return self._module_dict[name]


# What the codebase expects to exist:
MODELS = Registry("models")          # used by model definitions (DiT configs etc.) [file:70]
SCHEDULERS = Registry("schedulers")  # used by schedulers like RFlow/IDDPM [file:81]
