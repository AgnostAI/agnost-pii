"""JSON serialization that never raises RecursionError, for fail-closed paths
that must turn arbitrarily deep structures into text."""
import json


def dumps(obj):
    try:
        return json.dumps(obj, ensure_ascii=False)
    except RecursionError:
        return _dumps_iterative(obj)


def _dumps_iterative(obj):
    out = []
    stack = [("value", obj)]
    while stack:
        kind, item = stack.pop()
        if kind == "raw":
            out.append(item)
            continue
        if isinstance(item, dict):
            entries = list(item.items())
            stack.append(("raw", "}"))
            for i in range(len(entries) - 1, -1, -1):
                k, v = entries[i]
                stack.append(("value", v))
                stack.append(("raw", json.dumps(str(k), ensure_ascii=False) + ": "))
                if i:
                    stack.append(("raw", ", "))
            stack.append(("raw", "{"))
        elif isinstance(item, (list, tuple)):
            stack.append(("raw", "]"))
            for i in range(len(item) - 1, -1, -1):
                stack.append(("value", item[i]))
                if i:
                    stack.append(("raw", ", "))
            stack.append(("raw", "["))
        else:
            try:
                out.append(json.dumps(item, ensure_ascii=False))
            except (TypeError, ValueError):
                out.append(json.dumps(str(item), ensure_ascii=False))
    return "".join(out)
