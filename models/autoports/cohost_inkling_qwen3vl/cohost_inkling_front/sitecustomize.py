# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Loaded only by the Inkling member's vLLM frontend (its member env puts this directory first on PYTHONPATH).

tt-cohost 4c114bf sends worker calls with plain ``pickle``. Inkling is served with ``--trust-remote-code`` (its
config class comes from ``--hf-config-path``), and vLLM passes such a config between its own processes BY VALUE
(cloudpickle, through the ``VllmConfig`` reducer it registers on ``multiprocessing``'s ForkingPickler). In the engine
core the class is therefore not the one in ``sys.modules``, and plain pickle refuses ``init_worker``:
``PicklingError: Can't pickle <class 'transformers_modules.hf_config.<hash>.configuration_inkling2.Inkling2LoopTTConfig'>:
it's not the same object as ...``. This routes ``tt_cohost.rpc.send`` through ForkingPickler, so vLLM's reducer
carries the config by value as it does between its own processes; the device host reads it with plain
``pickle.loads`` as before. ForkingPickler's descriptor-passing reducers (torch tensors and storages, sockets,
Connections) are left out: they hand the receiver a file descriptor to fetch through multiprocessing's resource
sharer, which only a child of the sender can authenticate to, so the first shared-memory tensor in a worker call
killed the device host ("digest received was wrong", 2026-12-02). Those objects go by value, as with plain pickle.
Remove once tt-cohost pickles this way itself (tt-cohost rpc.dumps).
"""
import importlib.abc
import importlib.machinery
import sys


_FD_MODULES = ("torch", "socket", "multiprocessing")


def _patch(rpc):
    import copyreg
    import io
    import pickle
    from multiprocessing.reduction import ForkingPickler

    def dumps(obj):
        table = copyreg.dispatch_table.copy()
        for cls, reduce in ForkingPickler._extra_reducers.items():
            if cls.__module__.split(".")[0] not in _FD_MODULES:
                table[cls] = reduce
        buf = io.BytesIO()
        pickler = pickle.Pickler(buf, protocol=5)
        pickler.dispatch_table = table
        pickler.dump(obj)
        return buf.getvalue()

    def send(sock, obj):
        data = dumps(obj)
        sock.sendall(rpc._HEADER.pack(len(data)) + data)

    rpc.send = send


class _RpcHook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "tt_cohost.rpc":
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            _patch(module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _RpcHook())
