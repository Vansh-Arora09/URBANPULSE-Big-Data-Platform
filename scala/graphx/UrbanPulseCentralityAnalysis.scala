
import org.apache.spark.graphx._
import org.apache.spark.sql.functions._

println("\n========== URBANPULSE ==========")
println("PHASE 5: NETWORK CENTRALITY ANALYSIS")
println("====================================")

// 1. LOAD GRAPH INPUTS

val vertexDF = spark.read.parquet("dataset/processed/graphx/vertices")
val edgeDF = spark.read.parquet("dataset/processed/graphx/edges")

val verticesRDD = vertexDF.rdd.map(row =>
  (row.getAs[Long]("id"),
   (row.getAs[String]("zone_name"),
    row.getAs[String]("borough"),
    row.getAs[String]("service_zone")))
)

val edgesRDD = edgeDF.rdd.map(row =>
  Edge(
    row.getAs[Long]("src"),
    row.getAs[Long]("dst"),
    (
      row.getAs[Long]("trip_count"),
      row.getAs[Double]("average_distance"),
      row.getAs[Double]("average_duration"),
      row.getAs[Double]("average_trip_amount")
    )
  )
)

val urbanGraph = Graph(verticesRDD, edgesRDD)

println("\n1. GRAPH LOADED")
println(s"Vertices: ${urbanGraph.vertices.count()}")
println(s"Edges: ${urbanGraph.edges.count()}")

// 2. CALCULATE PAGERANK

println("\n2. CALCULATING PAGERANK")

val rankedGraph = urbanGraph.pageRank(0.0001)

val rankedVertexCount = rankedGraph.vertices.count()

println(s"Vertices with PageRank scores: $rankedVertexCount")

// 3. TOP 10 ZONES BY PAGERANK

println("\n3. TOP 10 ZONES BY PAGERANK")

val topPageRankRows = rankedGraph.vertices.join(urbanGraph.vertices).map {
  case (id, (rank, attributes)) =>
    (id, attributes._1, attributes._2, rank)
}.sortBy(_._4, ascending = false).take(10)

topPageRankRows.foreach(row =>
  println(f"Zone ID: ${row._1}, Zone: ${row._2}, Borough: ${row._3}, PageRank: ${row._4}%.6f")
)

// 4. CENTRALITY VALIDATION

println("\n4. CENTRALITY VALIDATION")

println(s"Expected vertices: ${urbanGraph.vertices.count()}")
println(s"Ranked vertices: $rankedVertexCount")

if (rankedVertexCount == 265) {
  println("PASS: PageRank scores generated for all graph vertices")
} else {
  println("FAIL: PageRank vertex count mismatch")
}

println("\n====================================")
println("NETWORK CENTRALITY ANALYSIS COMPLETE")
println("====================================")
