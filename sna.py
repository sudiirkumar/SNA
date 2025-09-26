from graph import Graph
import pandas as pd

def main(node_file, edge_file):
    G = Graph(node_file, edge_file)

    # 1. Extent of user-to-user interaction
    print("1) Extent of user-to-user interaction (friendship, tagging, likes):")
    friend_edges = G.filter_edges_by_type("friend_of")
    like_edges = G.filter_edges_by_type("liked")
    tag_edges = G.filter_edges_by_type("tagged_in")
    total_interactions = len(friend_edges) + len(like_edges) + len(tag_edges)
    print("   Friend edges:", len(friend_edges))
    print("   Like edges:", len(like_edges))
    print("   Tag edges:", len(tag_edges))
    print("   Total user-user interactions:", total_interactions)
    print("   Density:", G.density())
    print("   Degree distribution:", G.degree_distribution())
    print("   Clustering coefficient:", G.global_clustering(), "\n")

    # 2. Network evolution over time
    print("2) Evolution of user–group–post network over time:")
    df = G.edges_df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['year'] = df['timestamp'].dt.year
    evolution = df.groupby(['year','edge_type']).size()
    print(evolution, "\n")

    # 3. Isolated or peripheral users
    print("3) Isolated or peripheral users:")
    deg_cent = G.degree_centrality()
    bet_cent = G.betweenness_centrality()
    isolated = [u for u, d in deg_cent.items() if d == 0]
    peripheral = [u for u, d in deg_cent.items() if d < 0.05 and u not in isolated]
    print("   Isolated:", isolated)
    print("   Peripheral:", peripheral, "\n")

    # 4. Frequent interaction pairs
    print("4) Users who frequently interact (likes, tagging, co-membership):")
    df_users = df[df['edge_type'].isin(['liked','tagged_in','member_of'])]
    pair_counts = df_users.groupby(['source_id','target_id']).size().sort_values(ascending=False).head(10)
    print(pair_counts, "\n")

    # 5. Location-based clustering
    print("5) Do users from the same location cluster together?")
    loc_assort = G.assortativity('location')
    print("   Location assortativity:", loc_assort, "\n")

    # 6. User productivity distribution
    print("6) Distribution of user productivity (posts, likes, groups):")
    wrote = G.filter_edges_by_type("wrote")
    likes = G.filter_edges_by_type("liked")
    member = G.filter_edges_by_type("member_of")
    prod = {nid: 0 for nid in G.node_ids}
    for u,v in wrote: prod[u]+=1
    for u,v in likes: prod[u]+=1
    for u,v in member: prod[u]+=1
    print("   Top 10 productive users:")
    print(sorted(prod.items(), key=lambda x: x[1], reverse=True)[:10], "\n")

    # 7. New users/groups
    print("7) New users or groups forming:")
    node_df = pd.read_csv(node_file)
    node_df['join_timestamp'] = pd.to_datetime(node_df['join_timestamp'], errors='coerce')
    print(node_df.groupby([node_df['join_timestamp'].dt.year, 'node_type']).size(), "\n")

    # 8. Influential groups
    print("8) Groups that are most influential (many members/posts):")
    group_counts = df[df['edge_type'].isin(['member_of','belongs_to'])].groupby('target_id').size()
    print(group_counts.sort_values(ascending=False).head(10), "\n")

    # 9. Dominant clusters and topics
    print("9) Dominant user clusters and group topics:")
    comms = G.connected_components()
    print("   Number of components:", len(comms))
    group_topics = node_df[node_df['node_type'].str.lower() == "group"]['topic']
    group_topics = group_topics.dropna()
    group_topics = group_topics[group_topics.str.upper() != '_NA_']
    topic_counts = group_topics.value_counts().head(5)
    if not topic_counts.empty:
        print("   Top topics:")
        for topic, count in topic_counts.items():
            print(f"      {topic}: {count}")
    else:
        print("   Top topics: None found.")
    print()

    # 10. Topic shift over time
    print("10) How do topics of groups change over time?")
    node_df['year'] = node_df['join_timestamp'].dt.year
    group_df = node_df[node_df['node_type'].str.lower() == 'group']
    topic_evolution = group_df.groupby(['year','topic']).size()
    print(topic_evolution, "\n")

    # 11. Most influential users
    print("11) Who are the most influential users? (PageRank, Eigenvector)")
    pr = G.pagerank()
    ev = G.eigenvector_centrality()
    print("   Top 5 PageRank:", sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5])
    print("   Top 5 Eigenvector:", sorted(ev.items(), key=lambda x: x[1], reverse=True)[:5], "\n")

    # 12. Bridge users
    print("12) Which users act as bridges between groups? (Betweenness centrality)")
    print("   Top 5:", sorted(bet_cent.items(), key=lambda x: x[1], reverse=True)[:5], "\n")

    # 13. Reciprocity
    print("13) What fraction of relationships are mutual?")
    print("   Reciprocity:", G.reciprocity(edge_types=['friend_of','liked','tagged_in']), "\n")

    # 14. Tight friend circles
    print("14) Do users form tight friend circles?")
    print("   Global clustering:", G.global_clustering())
    print("   Transitivity:", G.transitivity(), "\n")

    # 15. Network connectivity
    print("15) Is the network well-connected or fragmented?")
    comps = G.connected_components()
    print("   Number of components:", len(comps))
    print("   Largest component size:", len(max(comps, key=len)) if comps else 0)
    print("   Diameter:", G.diameter(), "\n")

    # 16. Community strength
    print("16) How strong are the communities?")
    print("   Modularity:", G.modularity())
    print("   Permanence (avg):", G.permanence(), "\n")

    # 17. Assortativity by degree
    print("17) Do active users connect mostly to other active users?")
    print("   Degree assortativity:", G.assortativity('degree'), "\n")

    # 18. Super-active hubs
    print("18) Which users are super-active hubs (many connections)?")
    degs = G.degree()
    print("   Top 5 hubs:", sorted(degs.items(), key=lambda x: x[1], reverse=True)[:5], "\n")

    # 19. HITS hubs vs authorities
    print("19) Who are the best hubs vs authorities?")
    hubs, auths = G.hits()
    print("   Top 5 hubs:", sorted(hubs.items(), key=lambda x: x[1], reverse=True)[:5])
    print("   Top 5 authorities:", sorted(auths.items(), key=lambda x: x[1], reverse=True)[:5], "\n")
    
        # 20. Network resilience
    print("20) How resilient is the network to removal of top hubs?")
    top_hubs = sorted(degs.items(), key=lambda x: x[1], reverse=True)[:3]
    removed_nodes = [u for u, _ in top_hubs]
    remaining = [n for n in G.node_ids if n not in removed_nodes]

    # Recompute components after removal
    comps_after = []
    visited = set()
    for node in remaining:
        if node not in visited:
            comp = set()
            stack = [node]
            while stack:
                cur = stack.pop()
                if cur not in comp and cur in G.nodes:
                    comp.add(cur)
                    neighbors = [x for x in G.nodes[cur].adj_list if x not in removed_nodes]
                    stack.extend(set(neighbors) - comp)
            visited.update(comp)
            comps_after.append(comp)

    print("   Removed hubs:", removed_nodes)
    print("   Components before removal:", len(comps))
    print("   Components after removal:", len(comps_after), "\n")

    print("\n=============================================\n")

if __name__ == "__main__":
    main('nodes.csv', 'edges.csv')