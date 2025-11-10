import ast
import inspect
from dataclasses import is_dataclass
from typing import Any, List

from func_adl.util_ast import lambda_build


def resolve_syntatic_sugar(a: ast.AST) -> ast.AST:
    """Transforms python idioms into func_adl statements where it makes sense

    * List comprehensions are turned into `Select` statements
    * Generator expressions are turned into `Select` statements
    * A data class is converted into a dictionary.

    Args:
        a (ast.AST): The AST to scan for syntatic sugar

    Returns:
        ast.AST: The resolved syntax
    """
    class SugarResolver(ast.NodeTransformer):
        def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
            # Convert list comprehension to Select
            return ast.Call(
                func=ast.Name(id='Select', ctx=ast.Load()),
                args=[node.generators[0].iter, lambda_build(node.elt, node.generators[0].target)],
                keywords=[]
            )

        def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.AST:
            # Convert generator expression to Select
            return ast.Call(
                func=ast.Name(id='Select', ctx=ast.Load()),
                args=[node.generators[0].iter, lambda_build(node.elt, node.generators[0].target)],
                keywords=[]
            )

        def visit_Call(self, node: ast.Call) -> ast.AST:
            # Check if this is a dataclass constructor call
            if (isinstance(node.func, ast.Name) and 
                inspect.isclass(eval(node.func.id)) and 
                is_dataclass(eval(node.func.id))):
                return ast.Call(
                    func=ast.Name(id='dict', ctx=ast.Load()),
                    args=[],
                    keywords=[
                        ast.keyword(arg=k, value=v) 
                        for k, v in eval(node.func.id).__dataclass_fields__.items()
                    ]
                )
            return node

    return SugarResolver().visit(a)
