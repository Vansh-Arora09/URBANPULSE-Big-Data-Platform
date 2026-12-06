
import org.apache.spark.graphx._
import org.apache.spark.sql.functions._

// ================================================
// URBANPULSE - GRAPHX NETWORK CONSTRUCTION
// ================================================

println("\n========== URBANPULSE ==========")
println("PHASE 5: GRAPHX NETWORK CONSTRUCTION")
println("====================================")

// 1. LOAD PREPARED GRAPH DATA

val vertexDF = spark.read.parquet(
  "dataset/processed/graphx/vertices"
)

val edgeDF = spark.read.parquet(
  "dataset/processed/graphx/edges"
)

println("\n1. SOURCE DATA LOADED")

println("Vertex records: " + vertexDF.count())
println("Edge records: " + edgeDF.count())

// 2. CONVERT DATAFRAMES INTO GRAPHX RDDs

// Vertex ID -> (Zone name, Borough, Service zone)

val verticesRDD = vertexDF.rdd.map { row =>
  (
    row.getAs[Long]("id"),
    (
      row.getAs[String]("zone_name"),
      row.getAs[String]("borough"),
      row.getAs[String]("service_zone")
    )
  )
}

// Source ID, Destination ID -> Route attributes

val edgesRDD = edgeDF.rdd.map { row =>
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
}

// 3. CONSTRUCT GRAPH

println("\n2. CONSTRUCTING GRAPH")

val urbanGraph = Graph(verticesRDD, edgesRDD)

println("Graph constructed successfully!")

// 4. GRAPH STRUCTURE

println("\n3. GRAPH STRUCTURE")

val vertexCount = urbanGraph.vertices.count()
val edgeCount = urbanGraph.edges.count()

println("Total vertices: " + vertexCount)
println("Total edges: " + edgeCount)

// 5. IN-DEGREE AND OUT-DEGREE

println("\n4. VERTEX DEGREE ANALYSIS")

val inDegrees = urbanGraph.inDegrees
val outDegrees = urbanGraph.outDegrees

println("Vertices with incoming connections: " +
  inDegrees.count())

println("Vertices with outgoing connections: " +
  outDegrees.count())


// 5. TOP 10 ZONES BY OUT-DEGREE

println("\n5. TOP 10 ZONES BY OUT-DEGREE")

val topOutgoingRows = outDegrees.join(urbanGraph.vertices).map { case (id, (degree, attributes)) => (id, attributes._1, attributes._2, degree) }.sortBy(_._4, ascending = false).take(10)

topOutgoingRows.foreach(row => println(s"Zone ID: ${row._1}, Zone: ${row._2}, Borough: ${row._3}, Out-degree: ${row._4}"))

// 6. TOP 10 ZONES BY IN-DEGREE

println("\n6. TOP 10 ZONES BY IN-DEGREE")

val topIncomingRows = inDegrees.join(urbanGraph.vertices).map { case (id, (degree, attributes)) => (id, attributes._1, attributes._2, degree) }.sortBy(_._4, ascending = false).take(10)

topIncomingRows.foreach(row => println(s"Zone ID: ${row._1}, Zone: ${row._2}, Borough: ${row._3}, In-degree: ${row._4}"))


// 7. GRAPH VALIDATION

println("\n7. GRAPH VALIDATION")

println("Expected vertices: 265")
println("Actual vertices: " + vertexCount)

println("Expected edges: 35992")
println("Actual edges: " + edgeCount)

if (vertexCount == 265 && edgeCount == 35992) {
  println("PASS: Graph structure validated")
} else {
  throw new RuntimeException("Graph structure validation failed")
}

println("\n====================================")
println("GRAPHX NETWORK CONSTRUCTION COMPLETE")
println("====================================")
