import ast
from typing import Any, Dict, List, Optional, Tuple

from func_adl.ast.func_adl_ast_utils import FuncADLNodeTransformer
from func_adl.object_stream import ObjectStream


class _extract_metadata(FuncADLNodeTransformer):
    """Extract all the metadata from an expression, and remove the
    metadata nodes. Assume the metadata can all be bubbled to the top and
    has equal precedence.
    """

    def __init__(self):
        self._metadata: List[Dict[str, str]] = []

    @property
    def metadata(self) -> List[Dict[str, str]]:
        """Returns the metadata found while scanning expressions
        in the order it was encountered.

        Returns:
            List[Dict[str, str]]: List of all metadata found.
        """
        return self._metadata

    def visit_Call(self, node: ast.Call):
        """Detect a MetaData call, and remove it, storing the
        information.

        Args:
            node (ast.Call): The call node to process.

        Returns:
            ast.AST: The ast without the call node (if need be).
        """
        if isinstance(node.func, ast.Name) and node.func.id == "MetaData":
            if len(node.args) == 2:
                # Extract the metadata dictionary
                metadata_dict = ast.literal_eval(node.args[1])
                if isinstance(metadata_dict, dict):
                    self._metadata.append(metadata_dict)
                    # Return the inner expression (removing the metadata node)
                    return self.visit(node.args[0])
        
        # Not a metadata call, process normally
        return self.generic_visit(node)


def extract_metadata(a: ast.AST) -> Tuple[ast.AST, List[Dict[str, str]]]:
    """Returns the expresion with extracted metadata and the metadata, in order
    from the outter most to the inner most `MetaData` expressions.

    Args:
        a (ast.AST): The AST potentially containing metadata definitions

    Returns:
        Tuple[ast.AST, List[Dict[str, str]]]: a new AST without the metadata references
        and a list of metadata found.
    """
    e = _extract_metadata()
    a_new = e.visit(a)
    return a_new, e.metadata


def remove_empty_metadata(a: ast.AST) -> ast.AST:
    """Returns a new ast with any empty `MetaData` clauses removed.
    The old ast is not modified.

    Args:
        a (ast.AST): The AST of the query to clean up.

    Returns:
        ast.AST: The cleaned up AST.
    """

    class _cleaner(ast.NodeTransformer):

        def visit_Call(self, node: ast.Call):
            """TODO: Implement this function"""
            if isinstance(node.func, ast.Name) and node.func.id == "MetaData":
                # Check if the metadata is empty (second argument is an empty dict)
                if (len(node.args) >= 2 and 
                    isinstance(node.args[1], ast.Dict) and 
                    len(node.args[1].keys) == 0):
                    # Return the wrapped expression (first argument)
                    return self.visit(node.args[0])
            # For non-empty metadata or other calls, process normally
            return super().visit_Call(node)

    return _cleaner().visit(a)


def lookup_query_metadata(q: ObjectStream, metadata_name: str) -> Optional[Any]:
    """Walk back up the query tree to find metadata_name. Return `None` if not found.

    Args:
        q (ObjectStream): Object stream to walk back up.
        metadata_name (str): Name of the metadata item we are looking for

    Returns:
        Optional[Any]: Either the metadata value or `None`.
    """
    # Get the AST from the ObjectStream
    query_ast = q.query_ast
    
    # Extract all metadata from the AST
    _, metadata_list = extract_metadata(query_ast)
    
    # Search through the metadata for our name
    for metadata in metadata_list:
        if metadata_name in metadata:
            return metadata[metadata_name]
    
    # Not found
    return None
