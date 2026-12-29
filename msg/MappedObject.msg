# One object of the map. Position and size describe an axis-aligned box in the header frame.
uint32 id
string label                      # most voted class label
float32 label_share               # share of the votes for that label, 0 to 1
geometry_msgs/Point center
geometry_msgs/Vector3 size
uint32 views                      # number of keyframes that saw the object
