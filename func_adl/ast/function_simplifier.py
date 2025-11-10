# Various node visitors to clean up nested function calls of various types.
import ast
import copy
from typing import List, Tuple, Union, cast

from func_adl.ast.call_stack import argument_stack, stack_frame
from func_adl.ast.func_adl_ast_utils import (
    FuncADLNodeTransformer,
    is_call_of,
    unpack_Call,
)
from func_adl.util_ast import (
    function_call,
    lambda_body,
    lambda_body_replace,
    lambda_build,
    lambda_call,
    lambda_is_identity,
    lambda_is_true,
    lambda_unwrap,
)

argument_var_counter = 0


def arg_name():
    "Return a unique name that can be used as an argument"
    global argument_var_counter
    n = "arg_{0}".format(argument_var_counter)
    argument_var_counter += 1
    return n


def make_args_unique(a: ast.Lambda) -> ast.Lambda:
    """
    Replaces the lambda with a new lambda, with unique arguments names

    Args:
        a       Lambda function to be copied over

    Returns:
        l       New copy of the lambda. The original is unmodified.
    """

    class replace_args(ast.NodeTransformer):
        def __init__(self):
            ast.NodeTransformer.__init__(self)
            self._arg_stack: List[Tuple[str, str]] = []
            self._seen_lambda = False

        def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
            if self._seen_lambda:
                mapping = [(a.arg, a.arg) for a in node.args.args]
            else:
                mapping = [(a.arg, arg_name()) for a in node.args.args]
                self._seen_lambda = True

            for old, new in mapping:
                self._arg_stack.append((old, new))

            r = self.generic_visit(node)
            assert isinstance(r, ast.Lambda)

            r.args.args = [ast.arg(arg=new, annotation=None) for old, new in mapping]
            for arg in node.args.args:
                self._arg_stack.pop()

            return r

        def visit_Name(self, node: ast.Name) -> ast.Name:
            for n in reversed(self._arg_stack):
                if n[0] == node.id:
                    return ast.Name(id=n[1])
            return node

    return replace_args().visit(copy.deepcopy(a))


def convolute(ast_g: ast.Lambda, ast_f: ast.Lambda):
    "Return an AST that represents g(f(args))"
    # Combine the lambdas into a single call by calling g with f as an argument
    l_g = make_args_unique(lambda_unwrap(ast_g))
    l_f = make_args_unique(lambda_unwrap(ast_f))

    x = arg_name()
    f_arg = ast.Name(x, ast.Load())
    call_g = ast.Call(l_g, [ast.Call(l_f, [f_arg], [])], [])

    call_g_lambda = lambda_build(x, call_g)

    # Build a new call to nest the functions
    return call_g_lambda


def make_Select(source: ast.expr, selection: ast.expr):
    "Make a select, and return source is selection is an identity"
    return cast(
        ast.expr,
        (
            source
            if lambda_is_identity(selection)
            else function_call("Select", [source, selection])
        ),
    )


class FuncADLIndexError(Exception):
    """If we are doing an indexing operation and we are out of range, throw this."""

    def __init__(self, msg):
        Exception.__init__(self, msg)


def _is_method_call_on_first(node: ast.Call):
    """
    Determine if this is a call like First(seq).method(args).
    """
    if not isinstance(node.func, ast.Attribute):
        return False

    if not is_call_of(node.func.value, "First"):
        return False

    return True


class simplify_chained_calls(FuncADLNodeTransformer):
    """
    In order to cleanly evaluate things like tuples (which should not show up at the back end),
    we must move around various functions, evaluate others, etc., where we can. This AST
    transformer does that work.
    """

    def __init__(self):
        FuncADLNodeTransformer.__init__(self)

    def visit_Select_of_Select(self, parent: ast.Call, selection: ast.Lambda):
        """
        seq.Select(x: f(x)).Select(y: g(y))
        => Select(Select(seq, x: f(x)), y: g(y))
        is turned into
        seq.Select(x: g(f(x)))
        => Select(seq, x: g(f(x)))
        """
        _, parent_args = unpack_Call(parent)
        parent_seq = parent_args[0]
        parent_lambda = parent_args[1]
        
        # Combine the two lambdas
        combined_lambda = convolute(selection, parent_lambda)
        return make_Select(parent_seq, combined_lambda)

    def visit_Select_of_SelectMany(self, parent, selection):
        """
        seq.SelectMany(x: f(x)).Select(y: g(y))
        => Select(SelectMany(seq, x: f(x)), y: g(y))
        is turned into
        seq.SelectMany(x: f(x).Select(y: g(y)))
        => SelectMany(seq, x: Select(f(x), y: g(y)))
        """
        _, parent_args = unpack_Call(parent)
        parent_seq = parent_args[0]
        parent_lambda = parent_args[1]
        
        # Create a new Select inside the SelectMany
        new_select = make_Select(
            lambda_body(parent_lambda),
            selection
        )
        new_lambda = lambda_body_replace(parent_lambda, new_select)
        return function_call("SelectMany", [parent_seq, new_lambda])

    def call_Select(self, node: ast.Call, args: List[ast.AST]):
        """
        Transformation #1:
        seq.Select(x: f(x)).Select(y: g(y))
        => Select(Select(seq, x: f(x)), y: g(y))
        is turned into
        seq.Select(x: g(f(x)))
        => Select(seq, x: g(f(x)))

        Transformation #2:
        seq.SelectMany(x: f(x)).Select(y: g(y))
        => Select(SelectMany(seq, x: f(x)), y: g(y))
        is turned into
        seq.SelectMany(x: f(x).Select(y: g(y)))
        => SelectMany(seq, x: Select(f(x), y: g(y)))

        Transformation #3:
        seq.Where(x: f(x)).Select(y: g(y))
        => Select(Where(seq, x: f(x), y: g(y))
        is not altered.
        """
        seq = args[0]
        selection = args[1]
        
        if is_call_of(seq, "Select"):
            return self.visit_Select_of_Select(seq, selection)
        elif is_call_of(seq, "SelectMany"):
            return self.visit_Select_of_SelectMany(seq, selection)
        else:
            return node

    def visit_SelectMany_of_Select(self, parent_select: ast.Call, selection: ast.Lambda):
        """
        seq.Select(x: f(x)).SelectMany(y: g(y))
        => SelectMany(Select(seq, x: f(x)), y:g(y))
        is turned into
        seq.SelectMany(x: f(x).Select(y: g(y)))
        => SelectMany(seq, x: Select(f(x), y: g(y)))
        """
        _, parent_args = unpack_Call(parent_select)
        parent_seq = parent_args[0]
        parent_lambda = parent_args[1]
        
        # Combine the two lambdas
        combined_lambda = convolute(selection, parent_lambda)
        return function_call("SelectMany", [parent_seq, combined_lambda])

    def visit_SelectMany_of_SelectMany(self, parent: ast.Call, selection: ast.Lambda):
        """
        Transformation #1:
        seq.SelectMany(x: f(x)).SelectMany(y: f(y))
        => SelectMany(SelectMany(seq, x: f(x)), y: f(y))
        is turned into:
        seq.SelectMany(x: f(x).SelectMany(y: f(y)))
        => SelectMany(seq, x: SelectMany(f(x), y: f(y)))
        """
        _, parent_args = unpack_Call(parent)
        parent_seq = parent_args[0]
        parent_lambda = parent_args[1]
        
        # Create a new SelectMany inside the parent SelectMany
        new_select_many = function_call(
            "SelectMany",
            [lambda_body(parent_lambda), selection]
        )
        new_lambda = lambda_body_replace(parent_lambda, new_select_many)
        return function_call("SelectMany", [parent_seq, new_lambda])

    def call_SelectMany(self, node: ast.Call, args: List[ast.AST]):
        """
        Transformation #1:
        seq.SelectMany(x: f(x)).SelectMany(y: f(y))
        => SelectMany(SelectMany(seq, x: f(x)), y: f(y))
        is turned into:
        seq.SelectMany(x: f(x).SelectMany(y: f(y)))
        => SelectMany(seq, x: SelectMany(f(x), y: f(y)))

        Transformation #2:
        seq.Select(x: f(x)).SelectMany(y: g(y))
        => SelectMany(Select(seq, x: f(x)), y:g(y))
        is turned into
        seq.SelectMany(x: g(f(x)))
        => SelectMany(seq, x: g(f(x)))

        Transformation #3:
        seq.Where(x: f(x)).SelectMany(y: g(y))
        """
        seq = args[0]
        selection = args[1]
        
        if is_call_of(seq, "SelectMany"):
            return self.visit_SelectMany_of_SelectMany(seq, selection)
        elif is_call_of(seq, "Select"):
            return self.visit_SelectMany_of_Select(seq, selection)
        else:
            return node

    def visit_Where_of_Where(self, parent: ast.Call, filter: ast.Lambda):
        """
        seq.Where(x: f(x)).Where(x: g(x))
        => Where(Where(seq, x: f(x)), y: g(y))
        is turned into
        seq.Where(x: f(x) and g(y))
        => Where(seq, x: f(x) and g(y))
        """
        _, parent_args = unpack_Call(parent)
        parent_seq = parent_args[0]
        parent_filter = parent_args[1]
        
        # Combine the two filters with AND
        combined_filter = lambda_build(
            arg_name(),
            ast.BoolOp(
                ast.And(),
                [
                    lambda_call(parent_filter, ast.Name(arg_name(), ast.Load())),
                    lambda_call(filter, ast.Name(arg_name(), ast.Load()))
                ]
            )
        )
        return function_call("Where", [parent_seq, combined_filter])

    def visit_Where_of_Select(self, parent, filter):
        """
        seq.Select(x: f(x)).Where(y: g(y))
        => Where(Select(seq, x: f(x)), y: g(y))
        Is turned into:
        seq.Where(x: g(f(x))).Select(x: f(x))
        => Select(Where(seq, x: g(f(x)), f(x))
        """
        _, parent_args = unpack_Call(parent)
        parent_seq = parent_args[0]
        parent_lambda = parent_args[1]
        
        # Apply the filter to the original sequence
        combined_filter = convolute(filter, parent_lambda)
        where_call = function_call("Where", [parent_seq, combined_filter])
        return function_call("Select", [where_call, parent_lambda])

    def visit_Where_of_SelectMany(self, parent, filter):
        """
        seq.SelectMany(x: f(x)).Where(y: g(y))
        => Where(SelectMany(seq, x: f(x)), y: g(y))
        Is turned into:
        seq.SelectMany(x: f(x).Where(y: g(y)))
        => SelectMany(seq, x: Where(f(x), g(y)))
        """
        _, parent_args = unpack_Call(parent)
        parent_seq = parent_args[0]
        parent_lambda = parent_args[1]
        
        # Create a new Where inside the SelectMany
        new_where = function_call(
            "Where",
            [lambda_body(parent_lambda), filter]
        )
        new_lambda = lambda_body_replace(parent_lambda, new_where)
        return function_call("SelectMany", [parent_seq, new_lambda])

    def call_Where(self, node: ast.Call, args: List[ast.AST]) -> ast.AST:
        """
        Transformation #1:
        seq.Where(x: f(x)).Where(x: g(x))
        => Where(Where(seq, x: f(x)), y: g(y))
        is turned into
        seq.Where(x: f(x) and g(y))
        => Where(seq, x: f(x) and g(y))

        Transformation #2:
        seq.Select(x: f(x)).Where(y: g(y))
        => Where(Select(seq, x: f(x)), y: g(y))
        Is turned into:
        seq.Where(x: g(f(x))).Select(x: f(x))
        => Select(Where(seq, x: g(f(x)), f(x))

        Transformation #3:
        seq.SelectMany(x: f(x)).Where(y: g(y))
        => Where(SelectMany(seq, x: f(x)), y: g(y))
        Is turned into:
        seq.SelectMany(x: f(x).Where(y: g(y)))
        => SelectMany(seq, x: Where(f(x), g(y)))
        """
        seq = args[0]
        filter = args[1]
        
        if is_call_of(seq, "Where"):
            return self.visit_Where_of_Where(seq, filter)
        elif is_call_of(seq, "Select"):
            return self.visit_Where_of_Select(seq, filter)
        elif is_call_of(seq, "SelectMany"):
            return self.visit_Where_of_SelectMany(seq, filter)
        else:
            return node

    def select_method_call_on_first(self, node: ast.Call):
        """Turn
        First(seq).method(args)
        into
        First(Select(seq, s: s.method(args)))
        """
        assert isinstance(node.func, ast.Attribute)
        method_name = node.func.attr
        first_call = node.func.value
        _, first_args = unpack_Call(first_call)
        seq = first_args[0]
        
        # Create the lambda for the Select
        arg = arg_name()
        method_call = ast.Call(
            ast.Attribute(
                ast.Name(arg, ast.Load()),
                method_name,
                ast.Load()
            ),
            node.args,
            []
        )
        select_lambda = lambda_build(arg, method_call)
        
        # Create the new Select and First calls
        select_call = function_call("Select", [seq, select_lambda])
        return function_call("First", [select_call])

    def visit_Call(self, call_node):
        """We are looking for cases where an argument is another function or expression.
        In that case, we want to try to get an evaluation of the argument, and replace it in the
        AST of this function. This only works of the function we are calling is a lambda.

        Also, if this is a First() call, then move the call inside it.
        """
        if _is_method_call_on_first(call_node):
            return self.select_method_call_on_first(call_node)
            
        if is_call_of(call_node, "Select"):
            return self.call_Select(call_node, call_node.args)
        elif is_call_of(call_node, "SelectMany"):
            return self.call_SelectMany(call_node, call_node.args)
        elif is_call_of(call_node, "Where"):
            return self.call_Where(call_node, call_node.args)
            
        return call_node

    def visit_Subscript_Tuple(self, v: ast.Tuple, s: ast.Constant):
        """
        (t1, t2, t3...)[1] => t2

        Only works if index is a number
        """
        if not isinstance(s.value, int):
            return ast.Subscript(v, s, ast.Load())
            
        if s.value < 0 or s.value >= len(v.elts):
            raise FuncADLIndexError(f"Tuple index {s.value} out of range")
            
        return v.elts[s.value]

    def visit_Subscript_List(self, v: ast.List, s: ast.Constant):
        """
        [t1, t2, t3...][1] => t2

        Only works if index is a number
        """
        if not isinstance(s.value, int):
            return ast.Subscript(v, s, ast.Load())
            
        if s.value < 0 or s.value >= len(v.elts):
            raise FuncADLIndexError(f"List index {s.value} out of range")
            
        return v.elts[s.value]

    def visit_Subscript_Dict(self, v: ast.Dict, s: ast.Constant):
        """
        {t1, t2, t3...}[1] => t2
        """
        return self.visit_Subscript_Dict_with_value(v, s.value)

    def visit_Subscript_Dict_with_value(self, v: ast.Dict, s: Union[str, int]):
        """Do the lookup for the dict"""
        for i, key in enumerate(v.keys):
            if isinstance(key, ast.Constant) and key.value == s:
                return v.values[i]
                
        raise FuncADLIndexError(f"Key {s} not found in dictionary")

    def visit_Subscript_Of_First(self, first: ast.expr, s):
        """
        Convert a seq.First()[0]
        ==>
        seq.Select(l: l[0]).First()

        Other work will do the conversion as needed.
        """
        # Get the sequence from the First call
        _, first_args = unpack_Call(first)
        seq = first_args[0]
        
        # Create the lambda for the Select
        arg = arg_name()
        subscript = ast.Subscript(
            ast.Name(arg, ast.Load()),
            s,
            ast.Load()
        )
        select_lambda = lambda_build(arg, subscript)
        
        # Create the new Select and First calls
        select_call = function_call("Select", [seq, select_lambda])
        return function_call("First", [select_call])

    def visit_Subscript(self, node):
        """
        Simple Reduction
        (t1, t2, t3...)[1] => t2

        Move [] past a First()
        seq.First()[0] => seq.Select(j: j[0]).First()
        """
        v = node.value
        s = node.slice
        
        if isinstance(v, ast.Tuple) and isinstance(s, ast.Constant):
            return self.visit_Subscript_Tuple(v, s)
        elif isinstance(v, ast.List) and isinstance(s, ast.Constant):
            return self.visit_Subscript_List(v, s)
        elif isinstance(v, ast.Dict) and isinstance(s, ast.Constant):
            return self.visit_Subscript_Dict(v, s)
        elif is_call_of(v, "First"):
            return self.visit_Subscript_Of_First(v, s)
        else:
            return node

    def visit_Name(self, name_node):
        """Do lookup and see if we should translate or not."""
        return name_node

    def visit_Attribute_Of_First(self, first: ast.expr, attr: str):
        """
        Convert a seq.First().attr
        ==>
        seq.Select(l: l.attr).First()

        Other work will do the conversion as needed.
        """
        # Get the sequence from the First call
        _, first_args = unpack_Call(first)
        seq = first_args[0]
        
        # Create the lambda for the Select
        arg = arg_name()
        attribute = ast.Attribute(
            ast.Name(arg, ast.Load()),
            attr,
            ast.Load()
        )
        select_lambda = lambda_build(arg, attribute)
        
        # Create the new Select and First calls
        select_call = function_call("Select", [seq, select_lambda])
        return function_call("First", [select_call])

    def visit_Attribute(self, node):
        """
        If this is a reference against a dict, then we can de-ref it if there is a key.
        Otherwise, we need to make sure to make a new version of the Attribute so it does
        not get reused'
        """
        if is_call_of(node.value, "First"):
            return self.visit_Attribute_Of_First(node.value, node.attr)
        else:
            return node
