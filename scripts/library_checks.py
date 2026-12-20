"""Deterministic library dump and blocked-route inventory, used by the tests."""
from werkzeug.routing import IntegerConverter

LIBRARY_TABLES = ('persons', 'voice_samples', 'attributions', 'candidates')


def library_dump(db):
    return '\n'.join(sorted(sql for sql in db.iterdump()
                            if any(sql.startswith(f'INSERT INTO "{table}" VALUES')
                                   for table in LIBRARY_TABLES))).encode()


def blocked_routes(enabled):
    routes = {}
    for rule in enabled.url_map.iter_rules():
        if not (rule.rule.startswith(('/persons', '/samples', '/speakers/'))
                or '/persons/' in rule.rule):
            continue
        values = {name: 1 if isinstance(converter, IntegerConverter) else 'missing'
                  for name, converter in rule._converters.items()}
        _, path = rule.build(values)
        routes.setdefault(path, set()).update(rule.methods)
    methods = set.union(*routes.values()) | {
        'GET', 'HEAD', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS', 'TRACE', 'CONNECT',
    }
    for path in ('/persons/extra/path', '/samples/extra/path',
                 '/speakers/extra/path', '/persons-extra',
                 '/samples-extra', '/samples', '/speakers'):
        routes[path] = methods
    return routes, methods
