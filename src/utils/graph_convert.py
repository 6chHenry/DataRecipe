from typing import Dict, List, Tuple
import numpy as np


def adjacency_list_to_matrix(adjacency_list: Dict[str, List[str]], 
                           nodes: List[str] = None) -> Tuple[np.ndarray, List[str]]:
    """
    adjacency list to adjacency matrix
    
    Example:
        >>> adj_list = {"A": ["B", "C"], "B": ["C"], "C": []}
        >>> matrix, node_order = adjacency_list_to_matrix(adj_list)
        >>> print(matrix)
        [[0 1 1]
         [0 0 1] 
         [0 0 0]]
        >>> print(node_order)
        ['A', 'B', 'C']
    """

    if nodes is None:
        all_nodes = set()
        all_nodes.update(adjacency_list.keys())
        for neighbors in adjacency_list.values():
            all_nodes.update(neighbors)
        nodes = sorted(list(all_nodes))  
    
    node_to_index = {node: i for i, node in enumerate(nodes)}

    n = len(nodes)
    adjacency_matrix = np.zeros((n, n), dtype=int)
    
    for source_node, neighbors in adjacency_list.items():
        if source_node in node_to_index:
            source_idx = node_to_index[source_node]
            for target_node in neighbors:
                if target_node in node_to_index:
                    target_idx = node_to_index[target_node]
                    adjacency_matrix[source_idx][target_idx] = 1
    
    return adjacency_matrix, nodes


def adjacency_matrix_to_list(adjacency_matrix: np.ndarray, 
                           nodes: List[str]) -> Dict[str, List[str]]:
    """
    adjacency matrix to adjacency list
    
    Example:
        >>> matrix = np.array([[0, 1, 1], [0, 0, 1], [0, 0, 0]])
        >>> nodes = ['A', 'B', 'C']
        >>> adj_list = adjacency_matrix_to_list(matrix, nodes)
        >>> print(adj_list)
        {'A': ['B', 'C'], 'B': ['C']}
    """
    adjacency_list = {}
    n = len(nodes)
    
    for i in range(n):
        neighbors = []
        for j in range(n):
            if adjacency_matrix[i][j] == 1:
                neighbors.append(nodes[j])
        
        if neighbors:
            adjacency_list[nodes[i]] = neighbors
    
    return adjacency_list


def print_adjacency_matrix(adjacency_matrix: np.ndarray, 
                         nodes: List[str]) -> None:
    """
    Print the adjacency matrix in a formatted way, including node labels.
    """
    print("Adjacency Matrix:")
    print("   ", end="")
    for node in nodes:
        print(f"{node:>3}", end="")
    print()
    
    for i, node in enumerate(nodes):
        print(f"{node:>3}", end="")
        for j in range(len(nodes)):
            print(f"{adjacency_matrix[i][j]:>3}", end="")
        print()

