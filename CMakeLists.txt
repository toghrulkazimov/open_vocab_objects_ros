cmake_minimum_required(VERSION 3.8)
project(open_vocab_objects_ros)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

# The generated module is called open_vocab_objects_ros, so our own is called ov_objects.
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/MappedObject.msg"
  "msg/MappedObjectArray.msg"
  "srv/QueryObjects.srv"
  "srv/SaveObjectMap.srv"
  DEPENDENCIES geometry_msgs std_msgs
)
ament_export_dependencies(rosidl_default_runtime)

ament_python_install_package(ov_objects)

# Installed as programs with "env python3", so nodes use the active environment (and
# therefore torch) instead of the interpreter that runs colcon.
file(GLOB NODES CONFIGURE_DEPENDS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} nodes/*.py)
file(GLOB SCRIPTS CONFIGURE_DEPENDS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} scripts/*.py scripts/*.sh)
install(PROGRAMS ${NODES} ${SCRIPTS} DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(ov_objects_tests test TIMEOUT 300)
endif()

ament_package()
