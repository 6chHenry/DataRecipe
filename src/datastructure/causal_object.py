from typing import List, Optional, Dict, Set, Tuple
import json
from dataclasses import dataclass


@dataclass
class CausalObject:
    """
        category: The category of the object, e.g., "Apple", "Orange"
        name: The detailed name of the object, e.g., "Red Apple", "Green Apple"
        attributes: The list of attributes of the object (no duplicates)
        affordance: The list of affordances of the object (no duplicates)
        logic_graph: DAG representing logical relationships
                    - Cannot have edges from affordance to attribute
                    - Other edge types are allowed
    """
    category: str
    name: str
    attributes: List[str]
    affordance: List[str]
    logic_graph: Dict[str, List[str]]  # adjacency list representation
    
    def __init__(self, 
                 category: str = "", 
                 name: str = "", 
                 attributes: Optional[List[str]] = None, 
                 affordance: Optional[List[str]] = None):
        
        self.category = category
        self.name = name

        self.attributes = list(dict.fromkeys(attributes)) if attributes is not None else []
        self.affordance = list(dict.fromkeys(affordance)) if affordance is not None else []
        self.logic_graph = {}  # Initialize empty graph
    
    def add_attributes(self, attr: str) -> None:
        if attr not in self.attributes:
            self.attributes.append(attr)
    
    def remove_attributes(self, attr: str) -> None:
        if attr in self.attributes:
            self.attributes.remove(attr)

    def add_affordance(self, affordance: str) -> None:
        if affordance not in self.affordance:
            self.affordance.append(affordance)
    
    def remove_affordance(self, affordance: str) -> None:
        if affordance in self.affordance:
            self.affordance.remove(affordance)
    
    def has_attributes(self, attr: str) -> bool:
        return attr in self.attributes
    
    def has_affordance(self, affordance: str) -> bool:
        return affordance in self.affordance
    
    def get_attribute_node(self, attr: str) -> str:
        """Generate attribute node name in format: category.attribute.<value>"""
        return f"{self.category}.attribute.{attr}"
    
    def get_affordance_node(self, aff: str) -> str:
        """Generate affordance node name in format: category.affordance.<value>"""
        return f"{self.category}.affordance.{aff}"
    
    def get_all_nodes(self) -> List[str]:
        """Get all node names in the graph"""
        attribute_nodes = [self.get_attribute_node(attr) for attr in self.attributes]
        affordance_nodes = [self.get_affordance_node(aff) for aff in self.affordance]
        return attribute_nodes + affordance_nodes
    
    def add_edge(self, from_node: str, to_node: str) -> bool:
        """
        Add an edge to the logic graph with validation
        Returns True if edge was added, False if it violates constraints
        """
        # Convert input nodes to full node names if they're just the base names
        if from_node in self.attributes:
            from_node = self.get_attribute_node(from_node)
        elif from_node in self.affordance:
            from_node = self.get_affordance_node(from_node)
        
        if to_node in self.attributes:
            to_node = self.get_attribute_node(to_node)
        elif to_node in self.affordance:
            to_node = self.get_affordance_node(to_node)
        
        # Check if the edge violates the constraint: affordance -> attribute
        is_from_affordance = any(from_node == self.get_affordance_node(aff) for aff in self.affordance)
        is_to_attribute = any(to_node == self.get_attribute_node(attr) for attr in self.attributes)
        
        if is_from_affordance and is_to_attribute:
            return False  # Cannot add edge from affordance to attribute
        
        # Check if both nodes exist in the graph
        all_nodes = set(self.get_all_nodes())
        if from_node not in all_nodes or to_node not in all_nodes:
            return False  # Both nodes must exist
        
        # Add edge to adjacency list
        if from_node not in self.logic_graph:
            self.logic_graph[from_node] = []
        
        if to_node not in self.logic_graph[from_node]:
            self.logic_graph[from_node].append(to_node)
            
            # Check if adding this edge creates a cycle
            if self._has_cycle():
                # Remove the edge if it creates a cycle
                self.logic_graph[from_node].remove(to_node)
                if not self.logic_graph[from_node]:
                    del self.logic_graph[from_node]
                return False
        
        return True
    
    def remove_edge(self, from_node: str, to_node: str) -> bool:
        """Remove an edge from the logic graph"""
        if from_node in self.logic_graph and to_node in self.logic_graph[from_node]:
            self.logic_graph[from_node].remove(to_node)
            if not self.logic_graph[from_node]:
                del self.logic_graph[from_node]
            return True
        return False
    
    def _has_cycle(self) -> bool:
        """Check if the graph has a cycle using DFS"""
        visited = set()
        rec_stack = set()
        
        def dfs(node: str) -> bool:
            visited.add(node)
            rec_stack.add(node)
            
            if node in self.logic_graph:
                for neighbor in self.logic_graph[node]:
                    if neighbor not in visited:
                        if dfs(neighbor):
                            return True
                    elif neighbor in rec_stack:
                        return True
            
            rec_stack.remove(node)
            return False
        
        all_nodes = set(self.get_all_nodes())
        for node in all_nodes:
            if node not in visited:
                if dfs(node):
                    return True
        return False
    
    def get_edges(self) -> List[Tuple[str, str]]:
        """Get all edges in the logic graph"""
        edges = []
        for from_node, to_nodes in self.logic_graph.items():
            for to_node in to_nodes:
                edges.append((from_node, to_node))
        return edges
    
    def is_valid_graph(self) -> bool:
        """Check if the logic graph satisfies all constraints"""
        # Check for affordance -> attribute edges
        for from_node, to_nodes in self.logic_graph.items():
            is_from_affordance = any(from_node == self.get_affordance_node(aff) for aff in self.affordance)
            if is_from_affordance:
                for to_node in to_nodes:
                    is_to_attribute = any(to_node == self.get_attribute_node(attr) for attr in self.attributes)
                    if is_to_attribute:
                        return False
        
        # Check if it's acyclic
        return not self._has_cycle()
    
    def to_dict(self) -> dict:
        return {
            'category': self.category,
            'name': self.name,
            'attributes': self.attributes,
            'affordance': self.affordance,
            'logic_graph': self.logic_graph
        }
    
    def to_json(self, ensure_ascii: bool = False, indent: Optional[int] = 2) -> str:
        """
        Serialize the object to a JSON string.

        Args:
            ensure_ascii: Keep non-ASCII escaped if True; default False to keep readable.
            indent: Indentation spaces for pretty print. Set None for compact.

        Returns:
            JSON string representation of the object.
        """
        return json.dumps(self.to_dict(), ensure_ascii=ensure_ascii, indent=indent)
    
    @classmethod
    def from_dict(cls, data: dict) -> 'CausalObject':
        obj = cls(
            category=data.get('category', ''),
            name=data.get('name', ''),
            attributes=data.get('attributes', []),
            affordance=data.get('affordance', [])
        )
        obj.logic_graph = data.get('logic_graph', {})
        return obj
    
    def __str__(self) -> str:
        return f"CausalObject(category='{self.category}', name='{self.name}', " \
               f"attributes={len(self.attributes)}, affordances={len(self.affordance)})"
    
    def __repr__(self) -> str:
        return f"CausalObject(category='{self.category}', name='{self.name}', " \
               f"attributes={self.attributes}, affordance={self.affordance}, " \
               f"logic_graph={self.logic_graph})"