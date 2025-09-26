import streamlit as st
import pandas as pd
from graph import Graph

st.set_page_config(page_title="Social Network Analysis", layout="wide")
st.title(":bar_chart: Social Network Analysis Dashboard")

node_file = "nodes.csv"
edge_file = "edges.csv"
G = Graph(node_file, edge_file)
df = G.edges_df.copy()
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['year'] = df['timestamp'].dt.year
node_df = pd.read_csv(node_file)
node_df['join_timestamp'] = pd.to_datetime(node_df['join_timestamp'], errors='coerce')

questions = [
    "1. Extent of user-to-user interaction",
    "2. Evolution of user–group–post network over time",
    "3. Isolated or peripheral users",
    "4. Users who frequently interact",
    "5. Do users from the same location cluster together?",
    "6. Distribution of user productivity (posts, likes, groups)",
    "7. New users or groups forming",
    "8. Groups that are most influential (many members/posts)",
    "9. Dominant user clusters and group topics",
    "10. How do topics of groups change over time?",
    "11. Who are the most influential users? (PageRank, Eigenvector)",
    "12. Which users act as bridges between groups? (Betweenness centrality)",
    "13. What fraction of relationships are mutual?",
    "14. Do users form tight friend circles?",
    "15. Is the network well-connected or fragmented?",
    "16. How strong are the communities?",
    "17. Do active users connect mostly to other active users?",
    "18. Which users are super-active hubs (many connections)?",
    "19. Who are the best hubs vs authorities?",
    "20. How resilient is the network to removal of top hubs?"
]

selected = st.selectbox("Select a question to view its answer:", questions)

st.markdown("---")

if selected == questions[0]:
    col1, col2, col3, col4 = st.columns(4)
    friend_edges = G.filter_edges_by_type("friend_of")
    like_edges = G.filter_edges_by_type("liked")
    tag_edges = G.filter_edges_by_type("tagged_in")
    total_interactions = len(friend_edges) + len(like_edges) + len(tag_edges)
    col1.metric("Friend Edges", len(friend_edges))
    col2.metric("Like Edges", len(like_edges))
    col3.metric("Tag Edges", len(tag_edges))
    col4.metric("Total Interactions", total_interactions)
    st.caption(f"Density: {G.density():.3f}")
    st.caption(f"Clustering coefficient: {G.global_clustering():.3f}")
    st.bar_chart(pd.Series(G.degree_distribution()))

elif selected == questions[1]:
    evolution = df.groupby(['year','edge_type']).size().unstack(fill_value=0)
    st.line_chart(evolution)
    st.dataframe(evolution)

elif selected == questions[2]:
    deg_cent = G.degree_centrality()
    bet_cent = G.betweenness_centrality()
    isolated = [u for u, d in deg_cent.items() if d == 0]
    peripheral = [u for u, d in deg_cent.items() if d < 0.05 and u not in isolated]
    st.write(f"Isolated users ({len(isolated)}):", isolated)
    st.write(f"Peripheral users ({len(peripheral)}):", peripheral)

elif selected == questions[3]:
    df_users = df[df['edge_type'].isin(['liked','tagged_in','member_of'])]
    pair_counts = df_users.groupby(['source_id','target_id']).size().sort_values(ascending=False).head(10)
    st.dataframe(pair_counts.rename('Interactions').reset_index())

elif selected == questions[4]:
    loc_assort = G.assortativity('location')
    st.metric("Location Assortativity", f"{loc_assort:.3f}")

elif selected == questions[5]:
    wrote = G.filter_edges_by_type("wrote")
    likes = G.filter_edges_by_type("liked")
    member = G.filter_edges_by_type("member_of")
    prod = {nid: 0 for nid in G.node_ids}
    for u,v in wrote: prod[u]+=1
    for u,v in likes: prod[u]+=1
    for u,v in member: prod[u]+=1
    prod_sorted = sorted(prod.items(), key=lambda x: x[1], reverse=True)[:10]
    st.dataframe(pd.DataFrame(prod_sorted, columns=["User ID", "Productivity"]))
    st.bar_chart(pd.Series(dict(prod_sorted)))

elif selected == questions[6]:
    new_counts = node_df.groupby([node_df['join_timestamp'].dt.year, 'node_type']).size().unstack(fill_value=0)
    st.line_chart(new_counts)
    st.dataframe(new_counts)

elif selected == questions[7]:
    group_counts = df[df['edge_type'].isin(['member_of','belongs_to'])].groupby('target_id').size()
    st.dataframe(group_counts.sort_values(ascending=False).head(10).rename('Count').reset_index())
    st.bar_chart(group_counts.sort_values(ascending=False).head(10))

elif selected == questions[8]:
    comms = G.connected_components()
    st.metric("Number of Components", len(comms))
    group_topics = node_df[node_df['node_type'].str.lower() == "group"]['topic']
    group_topics = group_topics.dropna()
    group_topics = group_topics[group_topics.str.upper() != '_NA_']
    topic_counts = group_topics.value_counts().head(5)
    if not topic_counts.empty:
        st.dataframe(topic_counts.rename('Count').reset_index().rename(columns={'index':'Topic'}))
        st.bar_chart(topic_counts)
    else:
        st.info("Top topics: None found.")

elif selected == questions[9]:
    node_df['year'] = node_df['join_timestamp'].dt.year
    group_df = node_df[node_df['node_type'].str.lower() == 'group']
    topic_evolution = group_df.groupby(['year','topic']).size().unstack(fill_value=0)
    st.line_chart(topic_evolution)
    st.dataframe(topic_evolution)

elif selected == questions[10]:
    pr = G.pagerank()
    ev = G.eigenvector_centrality()
    pr_df = pd.DataFrame(sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5], columns=["User ID", "PageRank"])
    ev_df = pd.DataFrame(sorted(ev.items(), key=lambda x: x[1], reverse=True)[:5], columns=["User ID", "Eigenvector"])
    st.dataframe(pr_df)
    st.dataframe(ev_df)

elif selected == questions[11]:
    bet_cent = G.betweenness_centrality()
    bet_df = pd.DataFrame(sorted(bet_cent.items(), key=lambda x: x[1], reverse=True)[:5], columns=["User ID", "Betweenness"])
    st.dataframe(bet_df)

elif selected == questions[12]:
    st.metric("Reciprocity", f"{G.reciprocity(edge_types=['friend_of','liked','tagged_in']):.3f}")

elif selected == questions[13]:
    st.metric("Global Clustering", f"{G.global_clustering():.3f}")
    st.metric("Transitivity", f"{G.transitivity():.3f}")

elif selected == questions[14]:
    comps = G.connected_components()
    st.metric("Number of Components", len(comps))
    st.metric("Largest Component Size", len(max(comps, key=len)) if comps else 0)
    st.metric("Diameter", G.diameter())

elif selected == questions[15]:
    st.metric("Modularity", f"{G.modularity():.3f}")
    st.metric("Permanence (avg)", f"{G.permanence():.3f}")

elif selected == questions[16]:
    st.metric("Degree Assortativity", f"{G.assortativity('degree'):.3f}")

elif selected == questions[17]:
    degs = G.degree()
    deg_df = pd.DataFrame(sorted(degs.items(), key=lambda x: x[1], reverse=True)[:5], columns=["User ID", "Degree"])
    st.dataframe(deg_df)

elif selected == questions[18]:
    hubs, auths = G.hits()
    hubs_df = pd.DataFrame(sorted(hubs.items(), key=lambda x: x[1], reverse=True)[:5], columns=["User ID", "Hub Score"])
    auths_df = pd.DataFrame(sorted(auths.items(), key=lambda x: x[1], reverse=True)[:5], columns=["User ID", "Authority Score"])
    st.dataframe(hubs_df)
    st.dataframe(auths_df)

elif selected == questions[19]:
    degs = G.degree()
    top_hubs = sorted(degs.items(), key=lambda x: x[1], reverse=True)[:3]
    removed_nodes = [u for u, _ in top_hubs]
    remaining = [n for n in G.node_ids if n not in removed_nodes]
    comps = G.connected_components()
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
    st.write(f"Removed hubs: {removed_nodes}")
    st.metric("Components before removal", len(comps))
    st.metric("Components after removal", len(comps_after))
