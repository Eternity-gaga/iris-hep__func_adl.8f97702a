# Stuff to calculate a hash of an ast
import ast
import hashlib


def calc_ast_hash(a: ast.AST) ->str:
    """Calculate the hash for an AST.

    This hash takes into account everything about the ast,
    including the input datasets
    """
    ast_str = ast.dump(a)
    hash_obj = hashlib.sha256(ast_str.encode())
    return hash_obj.hexdigest()
