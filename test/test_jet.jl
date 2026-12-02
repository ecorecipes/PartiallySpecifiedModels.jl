using JET
using PartiallySpecifiedModels
using Test

@testset "JET static analysis" begin
    JET.test_package(PartiallySpecifiedModels; target_modules = (PartiallySpecifiedModels,), toplevel_logger = nothing)
end
