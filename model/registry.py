from importlib import import_module


MODEL_MODULES = {
    "e2e_varnet": "model.e2e_varnet",
    "feature_varnet": "model.feature_varnet",
    "promptmr": "model.promptmr",
}


def available_models():
    return sorted(MODEL_MODULES)


def add_model_args(parser):
    group = parser.add_argument_group("model")
    group.add_argument(
        "--model",
        type=str,
        default="e2e_varnet",
        choices=available_models(),
        help="Model package to train or reconstruct",
    )

    for module_path in MODEL_MODULES.values():
        module = import_module(module_path)
        if hasattr(module, "add_model_args"):
            module.add_model_args(parser)


def build_model(args):
    module = import_module(MODEL_MODULES[args.model])
    return module.build_model(args)
