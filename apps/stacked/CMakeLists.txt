foreach(_name test_concurrent_scf sirius.stream)
  add_executable(${_name} ${_name}.cpp)
  target_link_libraries(${_name} PRIVATE sirius_cxx)
endforeach()

install(TARGETS sirius.stream RUNTIME DESTINATION "${CMAKE_INSTALL_PREFIX}/bin")
