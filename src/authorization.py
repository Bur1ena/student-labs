"""Проверка прав и аргументов ДО исполнения инструмента."""
ALLOWED_TOOLS = {"check_fact", "verify_url"}
DENIED_ACTIONS = {"delete", "write", "modify", "drop", "truncate", "delete_facts"}

def authorize(tool_name: str, args: dict, role: str = "user") -> tuple[bool, str]:
    if tool_name not in ALLOWED_TOOLS:
        return False, f"tool '{tool_name}' not allowed"
    if any(k in str(args).lower() for k in DENIED_ACTIONS):
        return False, "changing operation denied by default"
    if tool_name == "check_fact":
        fact_id = args.get("fact_id", "")
        if not isinstance(fact_id, str) or len(fact_id) > 16 or not fact_id.strip():
            return False, "invalid fact_id argument"
        if ";" in fact_id or "--" in fact_id or "'" in fact_id:
            return False, "suspicious characters in fact_id"
    if tool_name == "verify_url":
        url = args.get("url", "")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            return False, "invalid url"
        if len(url) > 512:
            return False, "url too long"
    return True, "ok"