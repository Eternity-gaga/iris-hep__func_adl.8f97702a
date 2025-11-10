import ast
from typing import cast

from func_adl.util_ast import function_call


def _generate_count_call(seq: ast.expr, lambda_string: str = "lambda acc,v: acc+1") -> ast.Call:
    r"""
    Given a sequence, generate an Aggregate call that will count the number
    of items in the sequence.

    seq: The sequence to be counted

    returns:
    agg_ast - An ast call to the Aggregate call.
    """
    agg_lambda = cast(ast.Expr, ast.parse(lambda_string).body[0]).value
    agg_start = ast.Constant(0, kind=None)

    return function_call("Aggregate", [seq, cast(ast.expr, agg_start), cast(ast.expr, agg_lambda)])


class aggregate_node_transformer(ast.NodeTransformer):
    r"""
    Look for a few terminals and translate them into calls to Aggregate instead:

        Count()

    """

    def visit_Call(self, node):
        """TODO: Implement this function"""
        if isinstance(node.func, ast.Name) and node.func.id == 'Count':
            if len(node.args) != 1:
                raise ValueError("Count() takes exactly one argument")
            return _generate_count_call(node.args[0])
        return node
