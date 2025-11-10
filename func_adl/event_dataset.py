from abc import ABC, abstractmethod
import ast
from typing import Any, Optional, Type, TypeVar

from .object_stream import ObjectStream, executor_attr_name
from .util_ast import function_call

T = TypeVar("T")


class EventDataset(ObjectStream[T], ABC):
    r"""
    A source of event objects (a ROOT file, or a xAOD file). This class
    should be sub-classed with the information about the actual dataset, and
    should never be created on its own.
    """

    def __init__(self, item_type: Type = Any):
        """
        Should not be called directly. Make sure to initialize this ctor
        or tracking information will be lost.
        """

        # Create the base AST node.
        ed_ast = function_call("EventDataset", [])

        # Safely store a reference to our executor in the AST in an attribute not used by the
        # the native Python ast module.
        setattr(ed_ast, executor_attr_name, self.execute_result_async)

        # Safely store a reference to this object
        setattr(ed_ast, "_eds_object", self)

        # Let ObjectStream take care of passing around this AST.
        super().__init__(ed_ast, item_type)

    def __repr__(self):
        """TODO: Implement this function"""
        return f"<{self.__class__.__name__}(item_type={self._item_type})>"

    def __str__(self):
        return self.__class__.__name__

    @abstractmethod
    async def execute_result_async(self, a: ast.AST, title: Optional[str] = None) -> Any:
        """
        Override in your sub-class. The infrastructure will call this to render the result
        "locally", or as requested by the AST.
        """
        pass  # pragma: no cover


def find_EventDataset(a: ast.AST) ->ast.Call:
    """
    Given an input query ast, find the EventDataset `ast` and return it.

    Args:
        a:      An AST that represents a query

    Returns:
        The `EventDataset` `ast` at the root of this query. It will not be None.

    Exceptions:
        If there is more than one `EventDataset` found in the query or if there
        is no `EventDataset` at the root of the query, then an exception is thrown.
    """
    event_datasets = []
    for node in ast.walk(a):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "EventDataset":
            event_datasets.append(node)
    
    if not event_datasets:
        raise ValueError("No EventDataset found in the query")
    
    if len(event_datasets) > 1:
        raise ValueError("Multiple EventDatasets found in the query")
    
    if event_datasets[0] is not a:
        raise ValueError("EventDataset is not at the root of the query")
    
    return event_datasets[0]
