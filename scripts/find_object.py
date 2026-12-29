#!/usr/bin/env python3
"""Ask the running object mapper for an object in plain words.

find_object.py "something to read"
The results are also highlighted in RViz (/ov_objects/query_result).
"""
import argparse
import sys

import rclpy
from open_vocab_objects_ros.srv import QueryObjects


def ask(node, client, text, top_k):
    future = client.call_async(QueryObjects.Request(text=text, top_k=top_k))
    rclpy.spin_until_future_complete(node, future, timeout_sec=30)
    if future.result() is None:
        raise TimeoutError("the object mapper did not answer within 30 s")
    return future.result()


def connect(node):
    client = node.create_client(QueryObjects, "/ov_objects/query")
    if not client.wait_for_service(timeout_sec=15):
        sys.exit("no object mapper is running (service /ov_objects/query not found)")
    return client


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text")
    p.add_argument("--top", type=int, default=5)
    args = p.parse_args()
    rclpy.init()
    node = rclpy.create_node("find_object")
    r = ask(node, connect(node), args.text, args.top)
    print(f'"{args.text}": {r.message}')
    for n, (i, label, score, c) in enumerate(zip(r.ids, r.labels, r.scores, r.positions), 1):
        print(f"  {n}. {label:15s} #{i:<4d} similarity {score:.3f}  at ({c.x:.2f}, {c.y:.2f}, {c.z:.2f}) m")
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if r.success else 1)


if __name__ == "__main__":
    main()
