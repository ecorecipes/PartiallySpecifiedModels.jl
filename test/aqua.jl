using Test
using Aqua
using PartiallySpecifiedModels

@testset "Aqua.jl package quality checks" begin
    Aqua.test_all(PartiallySpecifiedModels)
end
