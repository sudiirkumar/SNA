import pandas as pd

class Node:
    def __init__(self, node_id, node_type, timestamp, username = '_NA_', location = '_NA_', content='_NA_', group_name = '_NA_', topic = '_NA_', community_id = 1):
        self.node_type = node_type
        self.node_id = node_id
        self.timestamp = timestamp
        self.username = username
        self.location = location
        self.content = content
        self.group_name = group_name
        self.topic = topic
        self.adj_list = []
        self.community_id = community_id
    
class Graph:
    def __init__(self, node_file, edge_file):
        nodes_df = pd.read_csv(node_file)
        self.communities = set()
        self.nodes = {}
        # Clean up _NA_ values: treat as None
        def clean_val(val):
            return None if pd.isna(val) or str(val).strip() == '_NA_' else val

        self.node_ids = list(nodes_df['node_id'])
        for _, row in nodes_df.iterrows():
            node_id = row['node_id']
            node_type = row['node_type']
            timestamp = clean_val(row['join_timestamp'])
            username = clean_val(row['username'])
            location = clean_val(row['location'])
            content = clean_val(row['content'])
            group_name = clean_val(row['group_name'])
            topic = clean_val(row['topic'])
            community_id = 1
            if 'community_id' in nodes_df.columns:
                community_id = row['community_id']
                self.communities.add(community_id)
            node = Node(node_id, node_type, timestamp, username, location, content, group_name, topic, community_id)
            self.nodes[node_id] = node

        # Map node_id to index for adjacency matrix
        self.node_id_to_idx = {nid: idx for idx, nid in enumerate(self.node_ids)}
        n = len(self.node_ids)
        self.adj_mat = [[0 for _ in range(n)] for _ in range(n)]

        # Load edges and build adj_list and adj_mat
        self.edges_df = pd.read_csv(edge_file)
        for _, row in self.edges_df.iterrows():
            src = row['source_id']
            tgt = row['target_id']
            # Add to adjacency list
            if src in self.nodes:
                self.nodes[src].adj_list.append(tgt)
            # Add to adjacency matrix
            if src in self.node_id_to_idx and tgt in self.node_id_to_idx:
                i = self.node_id_to_idx[src]
                j = self.node_id_to_idx[tgt]
                self.adj_mat[i][j] = 1
    def degree(self, node_id=None):
        """
        Returns the degree of a node (sum of indegree and outdegree) or a dict for all nodes if node_id is None.
        """
        if node_id:
            return self.indegree(node_id) + self.outdegree(node_id)
        else:
            return {nid: self.indegree(nid) + self.outdegree(nid) for nid in self.node_ids}

    def indegree(self, node_id=None):
        """
        Returns the indegree of a node or a dict for all nodes if node_id is None.
        """
        if node_id:
            idx = self.node_id_to_idx[node_id]
            return sum(self.adj_mat[i][idx] for i in range(len(self.node_ids)))
        else:
            return {nid: sum(self.adj_mat[i][self.node_id_to_idx[nid]] for i in range(len(self.node_ids))) for nid in self.node_ids}

    def outdegree(self, node_id=None):
        """
        Returns the outdegree of a node or a dict for all nodes if node_id is None.
        """
        if node_id:
            idx = self.node_id_to_idx[node_id]
            return sum(self.adj_mat[idx][j] for j in range(len(self.node_ids)))
        else:
            return {nid: sum(self.adj_mat[self.node_id_to_idx[nid]][j] for j in range(len(self.node_ids))) for nid in self.node_ids}
    
    def density(self):
        n = len(self.node_ids)
        m = sum(sum(row) for row in self.adj_mat)
        if n <= 1:
            return 0
        return m / (n * (n - 1))
    
    def filter_edges_by_type(self, edge_type):
        filtered = self.edges_df[self.edges_df['edge_type'] == edge_type]
        return list(zip(filtered['source_id'], filtered['target_id']))

    def filter_nodes_by_type(self, node_type):
        # Only return nodes of the given type, and skip any with None or _NA_ for key attributes
        return [node_id for node_id, node in self.nodes.items()
                if node.node_type == node_type and node.username not in (None, '_NA_')]
    
    def degree_distribution(self):
        """
        Returns a dict mapping degree value to number of nodes with that degree.
        """
        degs = self.degree()
        dist = {}
        for d in degs.values():
            dist[d] = dist.get(d, 0) + 1
        return dist
    
    def diameter(self):
        """
        Returns the diameter of the graph (longest shortest path in the largest connected component).
        """
        components = self.connected_components()
        if not components:
            return 0
        giant = max(components, key=len)
        max_len = 0
        for i in giant:
            for j in giant:
                if i != j:
                    l = self.path_length(i, j)
                    if l > max_len:
                        max_len = l
        return max_len
    
    def path_length(self, node1, node2):
        """
        Returns the shortest path length between node1 and node2 using BFS. Returns -1 if not connected.
        """
        from collections import deque
        visited = set()
        queue = deque([(node1, 0)])
        while queue:
            current, dist = queue.popleft()
            if current == node2:
                return dist
            visited.add(current)
            for neighbor in self.nodes[current].adj_list:
                if neighbor not in visited:
                    queue.append((neighbor, dist + 1))
                    visited.add(neighbor)
        return -1
    
    # --- Centrality Measures ---
    def degree_centrality(self):
        n = len(self.node_ids)
        return {nid: self.degree(nid) / (n - 1) for nid in self.node_ids}

    def closeness_centrality(self):
        from collections import deque
        n = len(self.node_ids)
        centrality = {}
        for node in self.node_ids:
            visited = {node}
            queue = deque([(node, 0)])
            dists = {node: 0}
            while queue:
                current, dist = queue.popleft()
                for neighbor in self.nodes[current].adj_list:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        dists[neighbor] = dist + 1
                        queue.append((neighbor, dist + 1))
            if len(dists) > 1:
                s = sum(dists.values())
                centrality[node] = (len(dists) - 1) / s if s > 0 else 0.0
            else:
                centrality[node] = 0.0
        return centrality

    def betweenness_centrality(self):
        from collections import deque, defaultdict
        n = len(self.node_ids)
        centrality = dict.fromkeys(self.node_ids, 0.0)
        for s in self.node_ids:
            stack = []
            pred = {w: [] for w in self.node_ids}
            sigma = dict.fromkeys(self.node_ids, 0)
            dist = dict.fromkeys(self.node_ids, -1)
            sigma[s] = 1
            dist[s] = 0
            queue = deque([s])
            while queue:
                v = queue.popleft()
                stack.append(v)
                for w in self.nodes[v].adj_list:
                    if dist[w] < 0:
                        queue.append(w)
                        dist[w] = dist[v] + 1
                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)
            delta = dict.fromkeys(self.node_ids, 0.0)
            while stack:
                w = stack.pop()
                for v in pred[w]:
                    delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w])
                if w != s:
                    centrality[w] += delta[w]
        scale = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
        for v in centrality:
            centrality[v] *= scale
        return centrality

    def eigenvector_centrality(self, max_iter=100, tol=1e-6):
        import numpy as np
        n = len(self.node_ids)
        A = np.array(self.adj_mat, dtype=float)
        x = np.ones(n)
        for _ in range(max_iter):
            x_new = A @ x
            x_new_norm = np.linalg.norm(x_new)
            if x_new_norm == 0:
                return {nid: 0.0 for nid in self.node_ids}
            x_new /= x_new_norm
            if np.linalg.norm(x - x_new) < tol:
                break
            x = x_new
        return {nid: float(val) for nid, val in zip(self.node_ids, x)}

    def katz_centrality(self, alpha=0.1, beta=1.0, max_iter=100, tol=1e-6):
        import numpy as np
        n = len(self.node_ids)
        A = np.array(self.adj_mat, dtype=float)
        x = np.ones(n)
        for _ in range(max_iter):
            x_new = alpha * (A @ x) + beta
            if np.linalg.norm(x - x_new) < tol:
                break
            x = x_new
        return {nid: float(val) for nid, val in zip(self.node_ids, x)}

    def pagerank(self, alpha=0.85, max_iter=100, tol=1e-6):
        import numpy as np
        n = len(self.node_ids)
        A = np.array(self.adj_mat, dtype=float)
        out_degree = A.sum(axis=1)
        M = np.zeros_like(A)
        for i in range(n):
            if out_degree[i] > 0:
                M[:, i] = A[i, :] / out_degree[i]
            else:
                M[:, i] = 1.0 / n
        x = np.ones(n) / n
        for _ in range(max_iter):
            x_new = alpha * (M @ x) + (1 - alpha) / n
            if np.linalg.norm(x - x_new, 1) < tol:
                break
            x = x_new
        return {nid: float(val) for nid, val in zip(self.node_ids, x)}

    def hits(self, max_iter=100, tol=1e-6):
        import numpy as np
        n = len(self.node_ids)
        A = np.array(self.adj_mat, dtype=float)
        h = np.ones(n)
        a = np.ones(n)
        for _ in range(max_iter):
            a_new = A.T @ h
            h_new = A @ a_new
            a_new_norm = np.linalg.norm(a_new)
            h_new_norm = np.linalg.norm(h_new)
            if a_new_norm > 0:
                a_new /= a_new_norm
            if h_new_norm > 0:
                h_new /= h_new_norm
            if np.linalg.norm(a - a_new) < tol and np.linalg.norm(h - h_new) < tol:
                break
            a, h = a_new, h_new
        return (
            {nid: float(val) for nid, val in zip(self.node_ids, h)},
            {nid: float(val) for nid, val in zip(self.node_ids, a)}
        )
    
    def connected_components(self):
        """
        Returns a list of sets, each set is a connected component (undirected, weakly connected for directed).
        """
        visited = set()
        components = []
        for node in self.node_ids:
            if node not in visited:
                comp = set()
                stack = [node]
                while stack:
                    n = stack.pop()
                    if n not in comp:
                        comp.add(n)
                        neighbors = set(self.nodes[n].adj_list)
                        # For undirected, add reverse edges
                        neighbors.update([src for src in self.node_ids if n in self.nodes[src].adj_list])
                        stack.extend(neighbors - comp)
                visited.update(comp)
                components.append(comp)
        return components
    
    def reciprocity(self, edge_types=None):
        """
        Returns the reciprocity of the graph for directed ties (fraction of edges that are reciprocated).
        Optionally filter by edge_types (list of types).
        """
        if edge_types is not None:
            edges = self.edges_df[self.edges_df['edge_type'].isin(edge_types)]
        else:
            edges = self.edges_df
        edge_set = set((row['source_id'], row['target_id']) for _, row in edges.iterrows())
        reciprocated = 0
        for (src, tgt) in edge_set:
            if (tgt, src) in edge_set:
                reciprocated += 1
        return reciprocated / len(edge_set) if edge_set else 0.0
    
    def transitivity(self):
        """
        Returns the transitivity of the graph (ratio of triangles to triplets).
        """
        triangles = 0
        triplets = 0
        for v in self.node_ids:
            neighbors = set(self.nodes[v].adj_list)
            k = len(neighbors)
            if k < 2:
                continue
            for n1 in neighbors:
                for n2 in neighbors:
                    if n1 != n2:
                        triplets += 1
                        if n2 in self.nodes[n1].adj_list:
                            triangles += 1
        # Each triangle is counted 6 times in directed graphs
        return (triangles / triplets) if triplets > 0 else 0.0
    
    def assortativity(self, attribute):
        """
        Returns the assortativity coefficient for a given node attribute (e.g., location, degree).
        Only works for categorical attributes or degree.
        """
        import collections
        if attribute == 'degree':
            attr = self.degree()
        else:
            attr = {nid: getattr(self.nodes[nid], attribute, None) for nid in self.node_ids}
        edges = [(src, tgt) for src in self.nodes for tgt in self.nodes[src].adj_list]
        if not edges:
            return 0.0
        # Build contingency table
        table = collections.defaultdict(lambda: collections.defaultdict(int))
        for src, tgt in edges:
            a = attr.get(src)
            b = attr.get(tgt)
            table[a][b] += 1
        # Compute probabilities
        total = sum(sum(row.values()) for row in table.values())
        pa = collections.Counter()
        pb = collections.Counter()
        for a in table:
            for b in table[a]:
                pa[a] += table[a][b]
                pb[b] += table[a][b]
        pa = {k: v / total for k, v in pa.items()}
        pb = {k: v / total for k, v in pb.items()}
        # Assortativity formula (Newman 2003)
        num = sum((k == l) * table[k][l] for k in table for l in table[k]) / total
        den = sum(pa[k] * pb.get(k, 0) for k in pa)
        return (num - den) / (1 - den) if (1 - den) != 0 else 0.0
    
    # --- Clustering and Network Properties ---
    def local_clustering(self, node_id, community_id = None):
        """
        Returns the local clustering coefficient for a node.
        """
        if community_id is None:
            neighbors = set(self.nodes[node_id].adj_list)
        else:
            neighbors = set()
            for x in self.nodes[node_id].adj_list:
                if self.nodes[x].community_id == self.nodes[node_id].community_id:
                    neighbors.add(x)
        if len(neighbors) < 2:
            return 0.0
        links = 0
        for n1 in neighbors:
            for n2 in neighbors:
                if n1 != n2 and n2 in self.nodes[n1].adj_list:
                    links += 1
        # Each edge counted twice in directed, so divide by (k*(k-1))
        k = len(neighbors)
        return links / (k * (k - 1)) if k > 1 else 0.0
            
    def filter_nodes_by_type(self, node_type):
        """
        Returns list of node_ids of given type (User, Post, Group).
        """
        return [nid for nid, node in self.nodes.items() if node.node_type == node_type]
    
    def edge_count_by_type(self, edge_type):
        """
        Returns the number of edges of a given type.
        """
        return len(self.edges_df[self.edges_df['edge_type'] == edge_type])

    def valid_groups(self):
        """
        Returns a set of all group names, excluding None or _NA_.
        """
        return set(node.group_name for node in self.nodes.values() if node.group_name not in (None, '_NA_'))

    def valid_topics(self):
        """
        Returns a set of all topics, excluding None or _NA_.
        """
        return set(node.topic for node in self.nodes.values() if node.topic not in (None, '_NA_'))

    def valid_usernames(self):
        """
        Returns a set of all usernames, excluding None or _NA_.
        """
        return set(node.username for node in self.nodes.values() if node.username not in (None, '_NA_'))

    def valid_locations(self):
        """
        Returns a set of all locations, excluding None or _NA_.
        """
        return set(node.location for node in self.nodes.values() if node.location not in (None, '_NA_'))

    def global_clustering(self):
        """
        Returns the average local clustering coefficient (global clustering coefficient).
        """
        coeffs = [self.local_clustering(nid) for nid in self.node_ids]
        return sum(coeffs) / len(coeffs) if coeffs else 0.0

    def permanence(self, node_id = None):
        if node_id:
            deg = self.degree(node_id)//2
            inside = 0
            outside = 0
            for x in self.nodes[node_id].adj_list:
                if self.nodes[x].community_id == self.nodes[node_id].community_id:
                    inside += 1
                else:
                    outside += 1
            cin = self.local_clustering(node_id, community_id=self.nodes[node_id].community_id)
            if outside==0 or deg==0:
                return None
            return (inside/(outside*deg)) - (1-cin)
        # Only sum valid (non-None) permanence values
        vals = [self.permanence(x) for x in self.node_ids]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        perm = sum(vals) / len(vals)
        return perm
    
    def modularity(self):
        E = len(self.edges_df)//2
        no_of_comm = len(self.communities)

        mod = 0.0
        for c in self.communities:
            no_of_edges = 0
            for _,row in self.edges_df.iterrows():
                if self.nodes[row['source_id']].community_id == self.nodes[row['target_id']].community_id and self.nodes[row['target_id']].community_id==c:
                    no_of_edges += 1
            no_of_edges //= 2
            deg = 0
            for k in self.node_ids:
                if self.nodes[k].community_id == c:
                    deg += self.degree(k)//2
            # print(c, no_of_edges, deg)
            mod += (no_of_edges/E) - (deg/(2*E))**2
        return mod