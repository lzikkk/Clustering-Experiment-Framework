import importlib
import sys as _sys

_LAZY_MAP = {
    'run_kmeans': ('.kmeans', 'run_kmeans'),
    'run_dbscan': ('.dbscan', 'run_dbscan'),
    'run_dpc': ('.dpc', 'run_dpc'),
    'run_dpcknn': ('.dpcknn', 'run_dpcknn'),
    'run_sc': ('.sc', 'run_sc'),
    'run_gfdc': ('.gfdc', 'run_gfdc'),
    'run_rkmeans': ('.rkmeans', 'run_rkmeans'),
    'run_ecm': ('.ecm', 'run_ecm'),
    'run_cbcg': ('.cbcg', 'run_cbcg'),
    'run_gbsc': ('.gbsc', 'run_gbsc'),
    'run_bfcm': ('.bfcm', 'run_bfcm'),
    'run_rlfcm': ('.rlfcm', 'run_rlfcm'),
    'run_automato': ('.automato', 'run_automato'),
    'run_agcpc': ('.agcpc', 'run_agcpc'),
    'run_rfkmeans': ('.rfkmeans', 'run_rfkmeans'),
    'run_dirfcm': ('.dirfcm', 'run_dirfcm'),
    'run_fcm': ('.fcm', 'run_fcm'),
    'run_spfcm': ('.spfcm', 'run_spfcm'),
    'run_hiacsp': ('.hiacsp', 'run_hiacsp'),
    'run_decs': ('.decs', 'run_decs'),
    'run_DECS': ('.decs', 'run_DECS'),
    'run_FcDEC': ('.decs', 'run_FcDEC'),
    'run_gbfcm': ('.gbfcm', 'run_gbfcm'),
    'run_shca': ('.shca', 'run_shca'),
}

_ALGO_ENTRIES = [
    ('KMeans', '.kmeans', 'run_kmeans'),
    ('DBSCAN', '.dbscan', 'run_dbscan'),
    ('DPC', '.dpc', 'run_dpc'),
    ('DPCKNN', '.dpcknn', 'run_dpcknn'),
    ('SC', '.sc', 'run_sc'),
    ('GFDC', '.gfdc', 'run_gfdc'),
    ('RKMeans', '.rkmeans', 'run_rkmeans'),
    ('ECM', '.ecm', 'run_ecm'),
    ('CBCG', '.cbcg', 'run_cbcg'),
    ('GBSC', '.gbsc', 'run_gbsc'),
    ('BFCM', '.bfcm', 'run_bfcm'),
    ('RL_FCM', '.rlfcm', 'run_rlfcm'),
    ('AuToMATo', '.automato', 'run_automato'),
    ('AG-CPC', '.agcpc', 'run_agcpc'),
    ('RFKMeans', '.rfkmeans', 'run_rfkmeans'),
    ('DirFCM', '.dirfcm', 'run_dirfcm'),
    ('FCM', '.fcm', 'run_fcm'),
    ('SPFCM', '.spfcm', 'run_spfcm'),
    ('HIACSP', '.hiacsp', 'run_hiacsp'),
    ('DECS', '.decs', 'run_DECS'),
    ('FcDEC', '.decs', 'run_FcDEC'),
    ('DECS-General', '.decs', 'run_decs'),
    ('GBFCM', '.gbfcm', 'run_gbfcm'),
    ('SHCA', '.shca', 'run_shca'),
]

_available_cache = None


def __getattr__(name):
    if name in _LAZY_MAP:
        mod_rel, func_name = _LAZY_MAP[name]
        module = importlib.import_module(mod_rel, package=__package__)
        attr = getattr(module, func_name)
        globals()[name] = attr
        return attr
    if name == 'AVAILABLE_ALGORITHMS':
        global _available_cache
        if _available_cache is not None:
            return _available_cache
        result = {}
        for algo, mod_rel, func_name in _ALGO_ENTRIES:
            module = importlib.import_module(mod_rel, package=__package__)
            result[algo] = getattr(module, func_name)
        globals()['AVAILABLE_ALGORITHMS'] = result
        _available_cache = result
        return result
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    base = set(globals().keys())
    return sorted(base | set(_LAZY_MAP.keys()) | {'AVAILABLE_ALGORITHMS'})


__all__ = sorted(set(_LAZY_MAP.keys()) | {'AVAILABLE_ALGORITHMS'})
