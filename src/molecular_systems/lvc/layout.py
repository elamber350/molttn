from collections.abc import Mapping
from dataclasses import dataclass, field

from chain_mapping.shared import is_label


@dataclass(frozen=True)
class RouterLayout:
    """Scalar routers between the electronic root and its bath chains.

    'tree' maps router names to sequences of children: strings are chain coordinates, and dictionaries define child routers.
    Both can appear in the same sequence.
    Chains whose coordinates appear nowhere attach to the root.
    The declared tree is used directly; empty routers are omitted.
    """

    tree: Mapping = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.routers()
        self.router_of_coord()

    def routers(self) -> dict[str, tuple[str, ...]]:
        """Return every declared router with its ancestors, outermost first."""
        out = {}

        def walk(tree, ancestors):
            if not isinstance(tree, Mapping):
                raise ValueError("A router tree must map router names to child sequences.")
            for name, members in tree.items():
                if not is_label(name):
                    raise ValueError("Router names must be labels of letters, digits and underscores.")
                if name in out:
                    raise ValueError(f"Router {name} appears more than once.")
                if not isinstance(members, (tuple, list)):
                    raise ValueError(f"Router {name} children must be a sequence of chain strings and router dictionaries.")
                out[name] = ancestors
                for child in members:
                    if isinstance(child, Mapping):
                        walk(child, (*ancestors, name))
                    elif not isinstance(child, str):
                        raise ValueError(f"Router {name} children must be chain strings or router dictionaries.")

        walk(self.tree, ())
        return out

    def router_of_coord(self) -> dict[str, str]:
        """Return the declared router of each listed coordinate."""
        out = {}

        def walk(tree):
            for name, members in tree.items():
                for child in members:
                    if isinstance(child, Mapping):
                        walk(child)
                    else:
                        if child in out:
                            raise ValueError(f"Coordinate {child} appears in more than one router.")
                        out[child] = name

        walk(self.tree)
        return out
