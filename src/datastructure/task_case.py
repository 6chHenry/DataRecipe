from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from .causal_object import CausalObject


@dataclass
class TaskCase:

    task_id: str
    task_name: str
    description: str
    emergency: str
    recovery: str
    objects: List[CausalObject]
    logic_graph: Dict[str, List[str]]
    
    def __init__(self,
                 task_id: str = "",
                 task_name: str = "",
                 description: str = "",
                 emergency: str = "",
                 recovery: str = "",
                 objects: Optional[List[CausalObject]] = None,
                 logic_graph: Optional[Dict[str, List[str]]] = None):

        self.task_id = task_id
        self.task_name = task_name
        self.description = description
        self.emergency = emergency
        self.recovery = recovery
        self.objects = objects if objects is not None else []
        
        if logic_graph is not None:
            self.logic_graph = logic_graph
        else:
            self.logic_graph = {}
            self._build_combined_logic_graph()

        self.task_node_num = self.get_max_graph_node_count()
    
    def add_object(self, causal_object: CausalObject) -> None:
        if causal_object not in self.objects:
            self.objects.append(causal_object)
            self._build_combined_logic_graph()
            self.task_node_num = self.get_max_graph_node_count()
    
    def remove_object(self, object_name: str) -> bool:
        for i, obj in enumerate(self.objects):
            if obj.name == object_name:
                self.objects.pop(i)
                self._build_combined_logic_graph()
                self.task_node_num = self.get_max_graph_node_count()
                return True
        return False
    
    def get_object_by_name(self, object_name: str) -> Optional[CausalObject]:
        for obj in self.objects:
            if obj.name == object_name:
                return obj
        return None
    
    def get_objects_by_category(self, category: str) -> List[CausalObject]:
        return [obj for obj in self.objects if obj.category == category]
    
    def get_object_names(self) -> List[str]:
        return [obj.name for obj in self.objects]
    
    def get_object_categories(self) -> List[str]:
        categories = [obj.category for obj in self.objects]
        return list(dict.fromkeys(categories)) 
    
    def _build_combined_logic_graph(self) -> None:
        """Initialize or rebuild the combined logic graph from all objects.

        If `logic_graph` is not explicitly provided on init, this aggregates
        all objects' `logic_graph`s into a single adjacency dict without
        duplicate edges.
        """
        self.logic_graph = {}
        
        for obj in self.objects:
            for from_node, to_nodes in obj.logic_graph.items():
                if from_node not in self.logic_graph:
                    self.logic_graph[from_node] = []
                
                for to_node in to_nodes:
                    if to_node not in self.logic_graph[from_node]:
                        self.logic_graph[from_node].append(to_node)
    
    def get_all_nodes(self) -> List[str]:
        nodes = set()
        nodes.update(self.logic_graph.keys())
        for to_nodes in self.logic_graph.values():
            nodes.update(to_nodes)
        return list(nodes)
    
    def get_combined_graph_node_count(self) -> int:
        return len(self.get_all_nodes())
    
    def get_combined_graph_edge_count(self) -> int:
        edge_count = 0
        for to_nodes in self.logic_graph.values():
            edge_count += len(to_nodes)
        return edge_count 
    
    def get_max_graph_node_count(self) -> int:
        """Compute the size of the largest connected component in `logic_graph`.

        The connectivity is computed on an undirected view of the current
        `logic_graph` (which is directed). Nodes are the union of all keys and
        all values in the adjacency. If there are no nodes, returns 0.
        """
        # Collect all nodes from keys and values
        nodes = set()
        nodes.update(self.logic_graph.keys())
        for tos in self.logic_graph.values():
            nodes.update(tos)

        if not nodes:
            return 0

        # Build undirected adjacency
        adj = {n: set() for n in nodes}
        for u, tos in self.logic_graph.items():
            for v in tos:
                adj[u].add(v)
                adj[v].add(u)

        # DFS/BFS to find largest connected component size
        visited = set()
        max_size = 0
        for n in nodes:
            if n in visited:
                continue
            size = 0
            stack = [n]
            visited.add(n)
            while stack:
                cur = stack.pop()
                size += 1
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            if size > max_size:
                max_size = size

        return max_size
    
    @property
    def node_num(self) -> int:
        """The node count metric for the task (largest connected component)."""
        return self.get_max_graph_node_count() 
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'task_id': self.task_id,
            'task_name': self.task_name,
            'node_num': self.node_num,
            'task_node_num': self.task_node_num,
            'description': self.description,
            'emergency': self.emergency,
            'recovery': self.recovery,
            'objects': [obj.to_dict() for obj in self.objects],
            'logic_graph': self.logic_graph
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskCase':
        objects = [CausalObject.from_dict(obj_data) for obj_data in data.get('objects', [])]
        
        task_case = cls(
            task_id=data.get('task_id', ''),
            task_name=data.get('task_name', ''),
            description=data.get('description', ''),
            emergency=data.get('emergency', ''),
            recovery=data.get('recovery', ''),
            objects=objects,
            logic_graph=data.get('logic_graph', None)  
        )

        # Always recompute to avoid inconsistencies with historical data
        task_case.task_node_num = task_case.get_max_graph_node_count()

        return task_case
    
    def __str__(self) -> str:
        return f"TaskCase(id='{self.task_id}', name='{self.task_name}', objects={len(self.objects)})"
    
    def __repr__(self) -> str:
        return f"TaskCase(task_id='{self.task_id}', " \
               f"task_name='{self.task_name}', " \
               f"description='{self.description}', " \
               f"emergency='{self.emergency}', " \
               f"recovery='{self.recovery}'. )"