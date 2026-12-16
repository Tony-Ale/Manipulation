# From the video to a task plan

Five [keyframes](../../annotations/keyframes.json) capture the changes in contact between the carton, hand, floor and container. Each keyframe becomes a graph. Its entries describe which pairs touched, which were apart and which contacts the video could not establish.

| Frame | Contact state |
|---:|---|
| 0 | The carton rests on the floor. |
| 177 | The hand holds the carton while the floor still supports it. |
| 252 | The hand carries the carton clear of the floor. |
| 357 | The carton sits inside the container while the hand still holds it. |
| 450 | The carton remains in the container after release. |

The five states and four [transition intervals](../tracking/events.json) form nine phases. At frame 357, the video shows the placement even though too few corners are visible to recover the carton’s exact pose. The graph retains that distinction.

The [simulation reference](../reference.json) stores all five graphs and a continuous path. The baseline uses the first graph to check the starting scene, adapts the path to the new object and checks the final contacts against the last graph.

[Build the task plan](../../../controller/demonstration/graphs/README.md) · [Review the contact labels](REVIEW_NOTES.md)
