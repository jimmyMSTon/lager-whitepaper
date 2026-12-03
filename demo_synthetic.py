"""Fictional generic policy corpus, not real organization records."""
from engine import Node, Engine
nodes = [
    Node("R1", "设备使用需要事先许可。", "synthetic", 0, 10, kind="rule"),
    Node("R2", "使用结束后应归还设备。", "synthetic", 11, 21, kind="rule"),
    Node("L1", "经许可使用设备后应归还。", "synthetic", None, None, kind="lemma", dependencies=("R1", "R2")),
]
if __name__ == "__main__":
    engine = Engine(nodes)
    result = engine.search("设备归还", k=2)
    print(result.selected)
    print(engine.evidence_bundle(result))
