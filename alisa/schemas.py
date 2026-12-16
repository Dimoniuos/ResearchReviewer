def json_schema_format(name, schema):
    return {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}
