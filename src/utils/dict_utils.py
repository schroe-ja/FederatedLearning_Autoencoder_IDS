from typing import Any

def merge_dicts(*dict_args: dict[str, Any]) -> dict[str, Any]:
    
    result = {}
    
    for dictionary in dict_args:
        result.update(dictionary)
    
    return result