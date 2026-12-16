using CoolPDLP
using CoolPDLP: IterationCounter, add_restart!, add_step!, instance
using Test

@testset "Single instance" begin
    iteration = IterationCounter(3, 6, 12)
    add_step!(iteration)
    @test iteration.outer == 3
    @test iteration.last_restart == 6
    @test iteration.total == 13
    add_restart!(iteration, false)
    @test iteration.outer == 3
    @test iteration.last_restart == 6
    add_restart!(iteration, true)
    @test iteration.outer == 4
    @test iteration.last_restart == 13
    @test iteration.total == 13
end

@testset "Batch" begin
    sol = PrimalDualSolution(zeros(6, 3), zeros(4, 3))
    iteration = IterationCounter(sol)
    @test iteration.outer == iteration.last_restart == [0, 0, 0]
    @test iteration.total == 0
    add_step!(iteration)
    add_step!(iteration)
    add_restart!(iteration, [true, false, true])
    add_step!(iteration)
    add_restart!(iteration, [false, false, true])
    @test iteration.outer == [1, 0, 2]
    @test iteration.last_restart == [2, 0, 3]
    @test iteration.total == 3
    iteration3 = instance(iteration, 3)
    @test (iteration3.outer, iteration3.last_restart, iteration3.total) == (2, 3, 3)
end
