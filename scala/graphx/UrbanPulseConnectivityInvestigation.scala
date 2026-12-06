
import org.apache.spark.graphx._
import org.apache.spark.graphx.lib.ConnectedComponents

// ================================================
// URBANPULSE
// PHASE 5: GRAPH CONNECTIVITY INVESTIGATION
// ================================================

println("\n========== URBANPULSE ==========")
println("PHASE 5: CONNECTIVITY INVESTIGATION")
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

val edgesRDD = edgeDF.rdd.map { row =>
  Edge(
    row.getAs[Long]("src"),
    row.getAs[Long]("dst"),
    row.getAs[Long]("trip_count")
  )
}

// 3. CONSTRUCT GRAPH

val urbanGraph = Graph(verticesRDD, edgesRDD)

println("\n2. GRAPH CONSTRUCTED")
println("Vertices: " + urbanGraph.numVertices)
println("Edges: " + urbanGraph.numEdges)

// 4. CALCULATE IN-DEGREE AND OUT-DEGREE

println("\n3. ANALYZING VERTEX CONNECTIVITY")

val inDegrees = urbanGraph.inDegrees
val outDegrees = urbanGraph.outDegrees

val verticesWithIncoming = inDegrees.count()
val verticesWithOutgoing = outDegrees.count()

println("Vertices with incoming connections: " + verticesWithIncoming)
println("Vertices with outgoing connections: " + verticesWithOutgoing)

// 5. IDENTIFY ZERO-DEGREE VERTICES

val zeroIncoming = urbanGraph.vertices
  .leftOuterJoin(inDegrees)
  .filter { case (_, (_, degree)) =>
    degree.getOrElse(0) == 0
  }
  .map { case (id, (attributes, _)) =>
    (id, attributes._1, attributes._2)
  }
  .collect()
  .sortBy(_._1)

val zeroOutgoing = urbanGraph.vertices
  .leftOuterJoin(outDegrees)
  .filter { case (_, (_, degree)) =>
    degree.getOrElse(0) == 0
  }
  .map { case (id, (attributes, _)) =>
    (id, attributes._1, attributes._2)
  }
  .collect()
  .sortBy(_._1)

// 6. DISPLAY CONNECTIVITY RESULTS

println("\n4. VERTICES WITH ZERO IN-DEGREE")
println("Count: " + zeroIncoming.length)

zeroIncoming.foreach { row =>
  println(s"Zone ID: ${row._1} | Zone: ${row._2} | Borough: ${row._3}")
}

println("\n5. VERTICES WITH ZERO OUT-DEGREE")
println("Count: " + zeroOutgoing.length)

zeroOutgoing.foreach { row =>
  println(s"Zone ID: ${row._1} | Zone: ${row._2} | Borough: ${row._3}")
}

// 7. IDENTIFY FULLY ISOLATED VERTICES

val isolatedVertices = urbanGraph.vertices
  .leftOuterJoin(inDegrees)
  .leftOuterJoin(outDegrees)
  .filter {
    case (_, ((_, inDegree), outDegree)) =>
      inDegree.getOrElse(0) == 0 &&
      outDegree.getOrElse(0) == 0
  }
  .map { case (id, ((attributes, _), _)) =>
    (id, attributes._1, attributes._2)
  }
  .collect()
  .sortBy(_._1)

println("\n6. FULLY ISOLATED VERTICES")
println("Count: " + isolatedVertices.length)

isolatedVertices.foreach { row =>
  println(s"Zone ID: ${row._1} | Zone: ${row._2} | Borough: ${row._3}")
}

// 8. CONNECTED COMPONENT ANALYSIS

println("\n7. CONNECTED COMPONENT CROSS-CHECK")

val componentGraph = ConnectedComponents.run(urbanGraph)

val componentCount = componentGraph.vertices
  .map { case (_, componentId) => (componentId, 1L) }
  .reduceByKey(_ + _)
  .count()

println("Connected components: " + componentCount)

// 9. FINAL VALIDATION

println("\n8. CONNECTIVITY VALIDATION")

println("Expected vertices: 265")
println("Actual vertices: " + urbanGraph.vertices.count())

println("Expected edges: 35992")
println("Actual edges: " + urbanGraph.edges.count())

println("Expected fully isolated vertices: 3")
println("Actual fully isolated vertices: " + isolatedVertices.length)

println("Expected connected components: 4")
println("Actual connected components: " + componentCount)

if (
  urbanGraph.vertices.count() == 265 &&
  urbanGraph.edges.count() == 35992 &&
  isolatedVertices.length == 3 &&
  componentCount == 4
) {
  println("PASS: Connectivity investigation completed successfully")
} else {
  println("WARNING: Connectivity results require further inspection")
}

println("\n====================================")
println("CONNECTIVITY INVESTIGATION COMPLETE")
println("====================================")