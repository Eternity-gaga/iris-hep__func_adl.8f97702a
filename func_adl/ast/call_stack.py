import ast
from typing import Dict, List, Optional


class argument_stack:
    """
    Simple stack class to hold name definitions. Each level
    can hide variables in the previous level if their names are the same.
    Otherwise it is possible to see them. When you pop a frame off,
    then all defined variables go away.
    """

    def __init__(self):
        """Initialize the stack with an empty list of frames"""
        self._frames: List[Dict[str, ast.AST]] = []

    def push_stack_frame(self):
        """Create a new frame in which to define variables"""
        self._frames.append({})

    def pop_stack_frame(self):
        """Remove the top most stack frame and discard the variables defined there"""
        if self._frames:
            self._frames.pop()

    def lookup_name(self, name: str, default: Optional[ast.AST]=None
        ) -> Optional[ast.AST]:
        """
        Look up name starting from the deepest frame
        on up until it is found.

        name - the name we should look up. Any object that can be a key in a dict
        default - returned if `name` can't be found.
        """
        # Search from top (most recent) frame to bottom
        for frame in reversed(self._frames):
            if name in frame:
                return frame[name]
        return default

    def define_name(self, name: str, val: ast.AST):
        """Add a definition to the current deepest stack frame"""
        if self._frames:
            self._frames[-1][name] = val


class stack_frame:
    """
    Python resource management class to deal with
    putting a stack frame on.
    """

    def __init__(self, arg_stack):
        self._arg_stack = arg_stack

    def __enter__(self):
        self._arg_stack.push_stack_frame()
        return None

    def __exit__(self, type, value, traceback):
        self._arg_stack.pop_stack_frame()
        return None
