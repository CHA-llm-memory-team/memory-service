"""A point-in-time property graph over the service's single assertion log."""

import re
from collections import defaultdict, deque

from .service import check, context, string


class Graph:
    """One authorized snapshot, used for one question and never cached."""

    def __init__(self, store, auth, query):
        (self.nodes, candidates, self.versions, self.pending, _, _, self.budget) = (
            store._read_rows(auth, query, graph=True)
        )
        self.text = query["text"]
        self.forward, self.reverse = defaultdict(list), defaultdict(list)
        self.values = defaultdict(dict)
        self.conflicts = set()
        self.incoming_conflicts = set()
        for _, item in candidates:
            source, key = item["tree_id"], item["attribute"]
            if not key.startswith("@"):
                self.values[source][key] = item
            elif item.get("conflict"):
                self.conflicts.add(source)
                self.incoming_conflicts.update(
                    t for t in item["targets"] if t in self.nodes
                )
            else:
                target = item["value"]["node"]
                if target not in self.nodes:
                    continue
                edge = dict(
                    subject=source,
                    relation=key[1:],
                    object=target,
                    sources=item["source_event_ids"],
                )
                self.forward[source].append((target, edge))
                self.reverse[target].append((source, edge))

    def entries(self):
        names = defaultdict(list)
        for node, (name, _) in self.nodes.items():
            names[name.casefold()].append(node)
        result = []
        for name, ids in names.items():
            if re.search(
                r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", self.text.casefold()
            ):
                if len(ids) != 1:
                    return []
                result.append(ids[0])
        return sorted(result)

    def options(self):
        return sorted(
            {kind for _, kind in self.nodes.values()}
            | {key for fields in self.values.values() for key in fields}
        )

    def _walk(self, entry, goal, depth):
        """Shortest proofs. Do not bounce from an object into a sibling."""
        found, conflict = {}, False
        is_kind = any(kind == goal for _, kind in self.nodes.values())
        for direction, adjacency in (("out", self.forward), ("in", self.reverse)):
            seen = {entry}
            queue = deque([(entry, [])])
            while queue:
                node, path = queue.popleft()
                if self.nodes[node][1] == goal and path:
                    if node not in found or len(path) < len(found[node][0]):
                        found[node] = (path, self.nodes[node][0])
                    continue
                # A scalar property belongs to the named object or a dependency.
                if direction == "out" and goal in self.values[node]:
                    item = self.values[node][goal]
                    if item.get("conflict"):
                        conflict = True
                    else:
                        edge = dict(
                            subject=node,
                            relation=goal,
                            value=item["value"],
                            sources=item["source_event_ids"],
                        )
                        found[node] = (path + [edge], item["value"])
                    continue
                if len(path) >= depth:
                    continue
                if direction == "out" and node in self.conflicts:
                    conflict = True
                if direction == "in" and node in self.incoming_conflicts and is_kind:
                    conflict = True
                for other, edge in adjacency[node]:
                    if other not in seen:
                        seen.add(other)
                        queue.append((other, path + [edge]))
        return found, conflict

    def search(self, goal, *, depth=3):
        """Joining on vertex IDs distinguishes shared resources from equal values."""
        check(type(depth) is int and 0 <= depth <= 4)
        goal = string(goal)
        entries = self.entries()

        def finish(items):
            result = context(items, self.budget)
            # Never present a partial list of dependents as complete.
            if result["truncated"]:
                result.update(
                    memory_context="", token_count=0, status="budget_exhausted"
                )
            return dict(result, versions=self.versions, entries=entries, goal=goal)

        if not entries or self.pending:
            return finish([dict(clarify=True)])
        if goal not in self.options():
            return finish([])
        results = []
        for entry in entries:
            found, conflict = self._walk(entry, goal, depth)
            if conflict:
                return finish([dict(conflict=True)])
            results.append(found)
        common = set.intersection(*(set(found) for found in results))
        items = []
        for node in sorted(common):
            items.append(
                dict(
                    node=node,
                    value=results[0][node][1],
                    paths=[
                        dict(entry=entry, edges=found[node][0])
                        for entry, found in zip(entries, results)
                    ],
                )
            )
        return finish(items)

    def ask(self, choose):
        """The model proposes a goal, never SQL, entity IDs or write commands."""
        options = self.options()
        if self.pending or not self.entries():
            return self.search("unknown")
        goal = choose(self.text, tuple(options))
        if goal not in options:
            return dict(
                context([dict(clarify=True)], self.budget),
                versions=self.versions,
                entries=self.entries(),
                goal=None,
            )
        return self.search(goal)
