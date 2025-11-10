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

    class syntax_transformer(ast.NodeTransformer):

        def resolve_generator(self, lambda_body: ast.expr, generators: List[ast
            .comprehension], node: ast.AST) ->ast.AST:
            """Translate a list comprehension or a generator to Select statements.

            `[j.pt() for j in jets] -> jets.Select(lambda j: j.pt())`

            Args:
                lambda_body (ast.AST): The target of the lambda expression
                generators (List[ast.comprehension]): The list of generators
                node (ast.AST): The original AST node

            Returns:
                ast.AST: The reformed ast (untouched if no expression detected)
            """
            if len(generators) != 1:
                return node
            
            gen = generators[0]
            # Create the lambda function
            lambda_args = [ast.arg(arg=gen.target.id, annotation=None)]
            lambda_func = ast.Lambda(args=ast.arguments(posonlyargs=[], args=lambda_args, 
                                kwonlyargs=[], kw_defaults=[], defaults=[]),
                                body=lambda_body)
        
            # Create the Select call
            select_call = ast.Attribute(value=gen.iter, attr='Select', ctx=ast.Load())
            return ast.Call(func=select_call, args=[lambda_func], keywords=[])

        def visit_ListComp(self, node: ast.ListComp) ->Any:
            """Translate a list comprehension into a Select statement"""
            new_node = self.resolve_generator(node.elt, node.generators, node)
            if new_node is not node:
                return new_node
            return node

        def visit_GeneratorExp(self, node: ast.GeneratorExp) ->Any:
            """Translate a generator into a Select statement"""
            new_node = self.resolve_generator(node.elt, node.generators, node)
            if new_node is not node:
                return new_node
            return node

        def convert_call_to_dict(self, a: ast.Call, node: ast.AST,
            sig_arg_names: List[str]) ->ast.AST:
            """Translate a data class into a dictionary.

            Args:
                a (ast.Call): The call node representing the data class instantiation
                node (ast.AST): The original AST node

            Returns:
                ast.AST: The reformed AST as a dictionary
            """
            keys = []
            values = []
            for name, arg in zip(sig_arg_names, a.args):
                keys.append(ast.Constant(value=name))
                values.append(arg)
        
            return ast.Dict(keys=keys, values=values)

        def visit_Call(self, node: ast.Call) ->Any:
            """
            This method checks if the call is to a dataclass or a named tuple and converts
            the call to a dictionary representation if so.

            Args:
                node (ast.Call): The AST Call node to visit.
            Returns:
                Any: The transformed node if it matches the criteria, otherwise the original node.
            """
            # Check if this is a dataclass constructor call
            if isinstance(node.func, ast.Name):
                try:
                    # Get the actual function/class being called
                    frame = inspect.currentframe()
                    while frame:
                        if node.func.id in frame.f_locals:
                            cls = frame.f_locals[node.func.id]
                            if is_dataclass(cls):
                                # Get the signature parameter names
                                sig = inspect.signature(cls)
                                param_names = [p.name for p in sig.parameters.values()]
                                return self.convert_call_to_dict(node, node, param_names)
                        frame = frame.f_back
                except:
                    pass
        
            return node

    return syntax_transformer().visit(a)
