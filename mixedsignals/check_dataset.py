import os

root = "/mnt/d/Mixed_signals/PointClouds"

for seq in sorted(os.listdir(root), key=lambda x: int(x) if x.isdigit() else x):
    seq_path = os.path.join(root, seq)
    if not os.path.isdir(seq_path):
        continue

    counts = {}
    for agent in sorted(os.listdir(seq_path)):
        agent_path = os.path.join(seq_path, agent)
        if not os.path.isdir(agent_path):
            continue

        n = len([
            f for f in os.listdir(agent_path)
            if os.path.isfile(os.path.join(agent_path, f))
        ])
        counts[agent] = n

    if len(set(counts.values())) > 1:
        print(f"Sequence {seq}: mismatch -> {counts}")