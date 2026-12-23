"""Line provenance for pyverilog's dataflow objects.

pyverilog keeps line numbers on AST nodes only. These patches copy them to the dataflow
objects, as three attributes:

* ``DFNode.argus_line``: line of the AST node a dataflow node was built from;
* ``Term.argus_line``: line of the signal's (first) declaration;
* ``Bind.argus_lines``: lines of all statements merged into a bind.

pyverilog rebuilds expression trees while it reorders them (branches are pulled out of
operators) and while it resolves blocking assignments; the replacement functions below do the
same rewriting and carry the tags along. The structure of the trees is unchanged, except that
two crashes are fixed: ``insertCond`` (called by pyverilog but never defined) and system calls
in ``reorder``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pyverilog.dataflow.reorder as df_reorder
from pyverilog.dataflow.bindvisitor import BindVisitor
from pyverilog.dataflow.dataflow import (
    DataFlow,
    DFBranch,
    DFConcat,
    DFDelay,
    DFNode,
    DFOperator,
    DFPartselect,
    DFPointer,
    DFSyscall,
)
from pyverilog.utils.scope import ScopeLabel
from pyverilog.utils.verror import FormatError

__all__ = ["apply_provenance_patches", "ast_line", "node_line"]

_APPLIED = False


def ast_line(node: Any) -> int:
    """Line of an AST node; synthesized nodes (line 0) take the largest line below them.

    pyverilog builds the ``Eq`` conditions of ``case`` items itself, without a line. Their
    largest child line is the case item's line.
    """
    line = getattr(node, "lineno", 0) or 0
    if line:
        return line
    cached = getattr(node, "_argus_child_line", None)
    if cached is None:
        children = getattr(node, "children", None)
        cached = max((ast_line(c) for c in children()), default=0) if callable(children) else 0
        if hasattr(node, "__dict__"):
            node._argus_child_line = cached
    return cached


def node_line(node: Any) -> int:
    """Own line tag of a dataflow node, ``0`` if it has none."""
    return getattr(node, "argus_line", 0)


def _tag(node: Any, line: int) -> Any:
    if line and isinstance(node, DFNode) and not node_line(node):
        node.argus_line = line
    return node


def _like(node: Any, source: Any) -> Any:
    """Copy the tag of ``source`` to a freshly built ``node``."""
    return _tag(node, node_line(source))


# ------------------------------------------------------------------ pyverilog.dataflow.reorder
def _insert_branch(base: Any, truenode: Any, falsenode: Any) -> Any:
    if isinstance(base, DFBranch):
        return _like(
            DFBranch(
                base.condnode,
                _insert_branch(base.truenode, truenode, falsenode),
                _insert_branch(base.falsenode, truenode, falsenode),
            ),
            base,
        )
    return _like(DFBranch(base, truenode, falsenode), base)


def _insert_unary(base: Any, op: str) -> Any:
    if isinstance(base, DFBranch):
        return _like(
            DFBranch(
                base.condnode, _insert_unary(base.truenode, op), _insert_unary(base.falsenode, op)
            ),
            base,
        )
    return DFOperator((base,), op)


def _distribute(nodes: Sequence[Any], build: Callable[[tuple[Any, ...]], Any]) -> Any:
    """Pull the first branch among ``nodes`` out of ``build(nodes)``, recursively."""
    for i, n in enumerate(nodes):
        if isinstance(n, DFBranch):
            head, tail = tuple(nodes[:i]), tuple(nodes[i + 1 :])
            return _like(
                DFBranch(
                    n.condnode,
                    _distribute((*head, n.truenode, *tail), build),
                    _distribute((*head, n.falsenode, *tail), build),
                ),
                n,
            )
    return build(tuple(nodes))


def _insert_op_list(nodes: Sequence[Any], op: str) -> Any:
    return _distribute(nodes, lambda ns: DFOperator(ns, op))


def _insert_op(left: Any, right: Any, op: str) -> Any:
    return _insert_op_list((left, right), op)


def _insert_concat(nodes: Sequence[Any]) -> Any:
    return _distribute(nodes, DFConcat)


def _insert_partselect(var: Any, msb: Any, lsb: Any) -> Any:
    if isinstance(var, DFBranch):
        return _like(
            DFBranch(
                var.condnode,
                _insert_partselect(var.truenode, msb, lsb),
                _insert_partselect(var.falsenode, msb, lsb),
            ),
            var,
        )
    return None if var is None else DFPartselect(var, msb, lsb)


def _insert_pointer(var: Any, ptr: Any) -> Any:
    if isinstance(var, DFBranch):
        return _like(
            DFBranch(
                var.condnode,
                _insert_pointer(var.truenode, ptr),
                _insert_pointer(var.falsenode, ptr),
            ),
            var,
        )
    return None if var is None else DFPointer(var, ptr)


def _reorder(tree: Any) -> Any:
    if isinstance(tree, DFBranch):
        truenode = _reorder(tree.truenode)
        falsenode = _reorder(tree.falsenode)
        condnode = _reorder(tree.condnode)
        if isinstance(condnode, DFBranch):
            return _insert_branch(condnode, truenode, falsenode)
        return _like(DFBranch(condnode, truenode, falsenode), tree)
    if isinstance(tree, DFOperator):
        nodes = [_reorder(n) for n in tree.nextnodes]
        return _distribute(nodes, lambda ns: _like(DFOperator(ns, tree.operator), tree))
    if isinstance(tree, DFConcat):
        nodes = [_reorder(n) for n in tree.nextnodes]
        return _distribute(nodes, lambda ns: _like(DFConcat(ns), tree))
    if isinstance(tree, DFPartselect):
        msb, lsb, var = _reorder(tree.msb), _reorder(tree.lsb), _reorder(tree.var)
        if isinstance(msb, DFBranch) or isinstance(lsb, DFBranch):
            raise FormatError("MSB and LSB should not be DFBranch")
        if var is None:
            return (
                None if isinstance(tree.var, DFBranch) else _like(DFPartselect(var, msb, lsb), tree)
            )
        return _leaves(var, lambda v: _like(DFPartselect(v, msb, lsb), tree))
    if isinstance(tree, DFPointer):
        ptr, var = _reorder(tree.ptr), _reorder(tree.var)
        if isinstance(ptr, DFBranch):
            return _like(
                DFBranch(
                    ptr.condnode,
                    _reorder(_like(DFPointer(var, ptr.truenode), tree)),
                    _reorder(_like(DFPointer(var, ptr.falsenode), tree)),
                ),
                ptr,
            )
        return _leaves(var, lambda v: _like(DFPointer(v, ptr), tree))
    if isinstance(tree, DFDelay):
        return _like(DFDelay(_reorder(tree.nextnode)), tree)
    if isinstance(tree, DFSyscall):
        return _like(DFSyscall(tree.syscall, tuple(_reorder(n) for n in tree.nextnodes)), tree)
    return tree  # None, terminals, constants, undefined, high impedance


def _leaves(var: Any, build: Callable[[Any], Any]) -> Any:
    """Apply ``build`` at the non-branch leaves of ``var`` (``None`` leaves stay ``None``)."""
    if isinstance(var, DFBranch):
        return _like(
            DFBranch(var.condnode, _leaves(var.truenode, build), _leaves(var.falsenode, build)),
            var,
        )
    return None if var is None else build(var)


# ------------------------------------------------------------------------------- patches
def apply_provenance_patches() -> None:
    """Install the provenance patches once per process (after the performance patches)."""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True

    df_reorder.reorder = _reorder
    df_reorder.insertBranch = _insert_branch
    df_reorder.insertCond = _insert_branch
    df_reorder.insertUnaryOp = _insert_unary
    df_reorder.insertOp = _insert_op
    df_reorder.insertOpList = _insert_op_list
    df_reorder.insertConcat = _insert_concat
    df_reorder.insertPartselect = _insert_partselect
    df_reorder.insertPointer = _insert_pointer

    make_tree = BindVisitor.makeDFTree

    def make_df_tree(self: Any, node: Any, scope: Any) -> Any:
        return _tag(make_tree(self, node, scope), ast_line(node))

    BindVisitor.makeDFTree = make_df_tree

    resolve = BindVisitor.resolveBlockingAssign

    def resolve_blocking_assign(self: Any, tree: Any, scope: Any) -> Any:
        resolved = resolve(self, tree, scope)
        if resolved is not tree and type(resolved) is type(tree):
            _like(resolved, tree)
        return resolved

    BindVisitor.resolveBlockingAssign = resolve_blocking_assign

    # Statement lines. Function calls bind their ports while an outer bind is being built, so
    # the current line is saved and restored.
    def with_line(method: Callable[..., Any], line_of: Callable[..., int]) -> Callable[..., Any]:
        def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            outer = getattr(self, "_argus_stmt_line", 0)
            self._argus_stmt_line = line_of(*args) or outer
            try:
                return method(self, *args, **kwargs)
            finally:
                self._argus_stmt_line = outer

        return wrapped

    BindVisitor.addBind = with_line(
        BindVisitor.addBind,
        lambda left, right, *_: ast_line(left) or ast_line(right),
    )
    BindVisitor.addInstancePortBind = with_line(
        BindVisitor.addInstancePortBind, lambda port, *_: ast_line(port)
    )
    BindVisitor.addInstanceParameterBind = with_line(
        BindVisitor.addInstanceParameterBind, lambda param, *_: ast_line(param)
    )

    make_bind = BindVisitor.makeBind

    def make_bind_tagged(self: Any, *args: Any, **kwargs: Any) -> Any:
        bind = make_bind(self, *args, **kwargs)
        line = getattr(self, "_argus_stmt_line", 0)
        bind.argus_lines = frozenset((line,)) if line else frozenset()
        return bind

    BindVisitor.makeBind = make_bind_tagged

    def set_bind(self: Any, name: Any, bind: Any) -> None:
        for current in self.binddict[name]:
            if current.msb == bind.msb and current.lsb == bind.lsb and current.ptr == bind.ptr:
                current.tree = bind.tree
                current.argus_lines = getattr(current, "argus_lines", frozenset()) | getattr(
                    bind, "argus_lines", frozenset()
                )
                return
        self.binddict[name] = [*self.binddict[name], bind]

    DataFlow.setBind = set_bind

    add_term = BindVisitor.addTerm

    def add_term_tagged(self: Any, node: Any, rscope: Any = None) -> None:
        add_term(self, node, rscope)
        scope = self.frames.getCurrent() if rscope is None else rscope
        term = self.dataflow.getTerm(scope + ScopeLabel(node.name, "signal"))
        if term is not None and not getattr(term, "argus_line", 0):
            term.argus_line = ast_line(node)

    BindVisitor.addTerm = add_term_tagged

    renamed = BindVisitor.getRenamedDst

    def get_renamed_dst(self: Any, dst: Any) -> Any:
        out = renamed(self, dst)
        for item in out:
            self.dataflow.getTerm(item[0]).argus_line = getattr(self, "_argus_stmt_line", 0)
        return out

    BindVisitor.getRenamedDst = get_renamed_dst
