"""
Example tree referenced below:
        root
        |-- a
        |   |-- a1
        |   `-- a2
        `-- b
            `-- b1
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable, Sequence

Site = str


@dataclass(frozen=True)
class TreeTopology:
    """Layout specification of a tree network."""

    root: Site
    sites: tuple[Site, ...]
    parent_by_site: dict[Site, Site | None]
    children_by_site: dict[Site, tuple[Site, ...]]

    @classmethod
    def from_bonds(
        cls, *, sites: Iterable[Site], bonds: Iterable[tuple[Site, Site]], root: Site, child_order_by_site: dict[Site, Sequence[Site]] | None = None
    ) -> "TreeTopology":
        """Build a TreeTopology object from sites and parent-to-child bonds."""
        site_tuple = tuple(sites)
        site_set = set(site_tuple)
        if len(site_tuple) != len(site_set):
            raise ValueError("Site identifiers must be unique")
        if root not in site_set:
            raise ValueError("Root not in site list.")

        parent_by_site: dict[Site, Site | None] = {site: None for site in site_tuple}
        children_by_site: dict[Site, list[Site]] = defaultdict(list)

        bond_count = 0
        for parent, child in bonds:
            bond_count += 1
            if parent not in site_set or child not in site_set:
                raise ValueError(f"Bond ({parent!r}, {child!r}) references unknown site.")
            if parent_by_site[child] is not None:
                raise ValueError(f"Site {child!r} has multiple parents.")
            parent_by_site[child] = parent
            children_by_site[parent].append(child)

        if bond_count != len(site_tuple) - 1:
            raise ValueError("Number sites =/= number bonds + 1.")
        if parent_by_site[root] is not None:
            raise ValueError("Root has parent.")

        # With one parent per non-root site, reaching every site from the root rules out cycles
        visited: set[Site] = set()
        queue: deque[Site] = deque([root])
        while queue:
            site = queue.popleft()
            visited.add(site)
            queue.extend(children_by_site[site])
        if visited != site_set:
            missing = site_set - visited
            raise ValueError(f"Your 'tree' is disconnected; missing sites: {missing!r}.")

        # Apply child order if provided, i.e. [parent, child_0, child_1, ..., child_{z-1}, physical]
        ordered_children_by_site: dict[Site, tuple[Site, ...]] = {}
        child_order_by_site = child_order_by_site or {}
        for site in site_tuple:
            default_children = tuple(children_by_site[site])
            if site not in child_order_by_site:
                ordered_children_by_site[site] = default_children
                continue
            requested = tuple(child_order_by_site[site])
            if len(requested) != len(default_children) or set(requested) != set(default_children):
                raise ValueError(f"child_order_by_site[{site!r}] must contain each child of {site!r} exactly once.")
            ordered_children_by_site[site] = requested

        return cls(root=root, sites=site_tuple, parent_by_site=parent_by_site, children_by_site=ordered_children_by_site)

    def parent_of(self, site: Site) -> Site | None:
        return self.parent_by_site[site]

    def children_of(self, site: Site) -> tuple[Site, ...]:
        return self.children_by_site[site]

    def child_axis_index(self, parent: Site, child: Site) -> int:
        return 1 + self.children_of(parent).index(child)

    def bonds(self) -> tuple[tuple[Site, Site], ...]:
        """List parent-to-child bonds in site and child order.

        For the example tree, returns:
        (("root", "a"), ("root", "b"), ("a", "a1"), ("a", "a2"), ("b", "b1"))
        """
        out: list[tuple[Site, Site]] = []
        for site in self.sites:
            for child in self.children_of(site):
                out.append((site, child))
        return tuple(out)

    def subtree_parents_first_sites(self, site: Site) -> tuple[Site, ...]:
        """List a subtree root and its descendants, each site before its children (DFS preorder).

        For the example tree specified at the top of the module, subtree_parents_first_sites("a") returns ("a", "a1", "a2")
        """
        order: list[Site] = []

        def walk(current: Site) -> None:
            order.append(current)
            for child in self.children_of(current):
                walk(child)

        walk(site)
        return tuple(order)

    def parents_first_sites(self) -> tuple[Site, ...]:
        """List all sites, each site before its children (DFS preorder).

        For the example tree specified at the top of the module, returns ("root", "a", "a1", "a2", "b", "b1")
        """
        return self.subtree_parents_first_sites(self.root)

    def children_first_sites(self) -> tuple[Site, ...]:
        """List all sites, each site after its children (DFS postorder).

        For the example tree, returns ("a1", "a2", "a", "b1", "b", "root")
        """
        order: list[Site] = []

        def walk(site: Site) -> None:
            for child in self.children_of(site):
                walk(child)
            order.append(site)

        walk(self.root)
        return tuple(order)
