from __future__ import annotations

import ast
import copy
import logging
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Generic,
    Iterable,
    List,
    Optional,
    Type,
    TypeVar,
    Union,
)

from make_it_sync import make_sync

from func_adl.util_types import unwrap_iterable

from .util_ast import as_ast, check_ast, function_call, parse_as_ast

# Attribute that will be used to store the executor reference
executor_attr_name = "_func_adl_executor"

T = TypeVar("T")
S = TypeVar("S")


class ReturnedDataPlaceHolder:
    """Type returned for awkward, etc.,"""

    pass


def _local_simplification(a: ast.Lambda) -> ast.Lambda:
    """Simplify the AST by removing unnecessary statements and
    syntatic sugar
    """
    from func_adl.ast.syntatic_sugar import resolve_syntatic_sugar

    r = resolve_syntatic_sugar(a)
    assert isinstance(r, ast.Lambda), "resolve_syntatic_sugar must return a lambda"
    return r


class ObjectStream(Generic[T]):
    def __init__(self, the_ast: ast.expr, item_type: Type=Any):
        self._q_ast = the_ast
        self._item_type = item_type
        self._metadata = {}
        self._q_metadata = {}

    @property
    def item_type(self) -> Type:
        return self._item_type

    @property
    def query_ast(self) -> ast.expr:
        return self._q_ast

    def clone_with_new_ast(self, new_ast: ast.AST, new_type: type[S]) -> ObjectStream[S]:
        new_stream = ObjectStream(new_ast, new_type)
        new_stream._metadata = copy.deepcopy(self._metadata)
        new_stream._q_metadata = copy.deepcopy(self._q_metadata)
        return new_stream

    def SelectMany(self, func: Union[str, ast.Lambda, Callable[[T], Iterable[S]]], 
                 known_types: Dict[str, Any]={}) -> ObjectStream[S]:
        func_ast = parse_as_ast(func, known_types)
        func_ast = _local_simplification(func_ast)
        new_ast = function_call('SelectMany', [self._q_ast, func_ast])
        return self.clone_with_new_ast(new_ast, unwrap_iterable(func_ast.returns))

    def Select(self, f: Union[str, ast.Lambda, Callable[[T], S]],
             known_types: Dict[str, Any]={}) -> ObjectStream[S]:
        func_ast = parse_as_ast(f, known_types)
        func_ast = _local_simplification(func_ast)
        new_ast = function_call('Select', [self._q_ast, func_ast])
        return self.clone_with_new_ast(new_ast, func_ast.returns)

    def Where(self, filter: Union[str, ast.Lambda, Callable[[T], bool]],
            known_types: Dict[str, Any]={}) -> ObjectStream[T]:
        func_ast = parse_as_ast(filter, known_types)
        func_ast = _local_simplification(func_ast)
        new_ast = function_call('Where', [self._q_ast, func_ast])
        return self.clone_with_new_ast(new_ast, self._item_type)

    def MetaData(self, metadata: Dict[str, Any]) -> ObjectStream[T]:
        new_stream = self.clone_with_new_ast(self._q_ast, self._item_type)
        for k, v in metadata.items():
            if k in new_stream._metadata:
                logging.warning(f'Overwriting metadata key {k}')
            new_stream._metadata[k] = v
        return new_stream

    def QMetaData(self, metadata: Dict[str, Any]) -> ObjectStream[T]:
        new_stream = self.clone_with_new_ast(self._q_ast, self._item_type)
        for k, v in metadata.items():
            if k in new_stream._q_metadata:
                logging.warning(f'Overwriting query metadata key {k}')
            new_stream._q_metadata[k] = v
        return new_stream

    def AsPandasDF(self, columns: Union[str, List[str]]=[]) -> ObjectStream[ReturnedDataPlaceHolder]:
        if isinstance(columns, str):
            columns = [columns]
        new_ast = function_call('AsPandasDF', [self._q_ast, as_ast(columns)])
        return self.clone_with_new_ast(new_ast, ReturnedDataPlaceHolder)

    def AsROOTTTree(self, filename: str, treename: str, columns: Union[str, List[str]]=[]) -> ObjectStream[ReturnedDataPlaceHolder]:
        if isinstance(columns, str):
            columns = [columns]
        new_ast = function_call('AsROOTTTree', [self._q_ast, as_ast(filename), as_ast(treename), as_ast(columns)])
        return self.clone_with_new_ast(new_ast, ReturnedDataPlaceHolder)

    def AsParquetFiles(self, filename: str, columns: Union[str, List[str]]=[]) -> ObjectStream[ReturnedDataPlaceHolder]:
        if isinstance(columns, str):
            columns = [columns]
        new_ast = function_call('AsParquetFiles', [self._q_ast, as_ast(filename), as_ast(columns)])
        return self.clone_with_new_ast(new_ast, ReturnedDataPlaceHolder)

    def AsAwkwardArray(self, columns: Union[str, List[str]]=[]) -> ObjectStream[ReturnedDataPlaceHolder]:
        if isinstance(columns, str):
            columns = [columns]
        new_ast = function_call('AsAwkwardArray', [self._q_ast, as_ast(columns)])
        return self.clone_with_new_ast(new_ast, ReturnedDataPlaceHolder)

    def _get_executor(self, executor: Optional[Callable[[ast.AST, Optional[str]], Awaitable[Any]]]=None) -> Callable[[ast.AST, Optional[str]], Awaitable[Any]]:
        if executor is not None:
            return executor
        if hasattr(self, executor_attr_name):
            return getattr(self, executor_attr_name)
        raise ValueError('No executor has been defined for this ObjectStream')
