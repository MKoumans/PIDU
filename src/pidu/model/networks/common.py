from typing import Any, Dict


def select_dict_from_subset(dict_: Dict[str, Any], model_name: str) -> Any | None:
    return next((v for k, v in dict_.items() if model_name.startswith(k)), None)
