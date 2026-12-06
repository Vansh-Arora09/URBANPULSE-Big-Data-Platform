
import org.apache.spark.graphx._
import org.apache.spark.graphx.lib.ConnectedComponents

// ================================================
// URBANPULSE
// PHASE 5: CONNECTED COMPONENTS ANALYSIS
// ================================================

println("\n========== URBANPULSE ==========")
println("PHASE 5: CONNECTED COMPONENTS ANALYSIS")
println("========================================")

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

// 4. RUN CONNECTED COMPONENTS

println("\n3. RUNNING CONNECTED COMPONENTS")

val connectedGraph = ConnectedComponents.run(urbanGraph)

// 5. CALCULATE COMPONENT SIZES

println("\n4. COMPONENT SIZE ANALYSIS")

val componentSizes = connectedGraph.vertices
  .map { case (vertexId, componentId) =>
    (componentId, 1L)
  }
  .reduceByKey(_ + _)
  .sortBy(_._2, ascending = false)
  .collect()

println("Total connected components: " + componentSizes.length)

componentSizes.zipWithIndex.foreach {
  case ((componentId, size), index) =>
    println(
      s"Component ${index + 1} | Label: $componentId | Vertices: $size"
    )
}

// 6. IDENTIFY SINGLETON COMPONENTS

println("\n5. SINGLETON COMPONENT ANALYSIS")

val singletonLabels = componentSizes
  .filter(_._2 == 1L)
  .map(_._1)
  .toSet

val singletonVertices = connectedGraph.vertices
  .filter { case (_, componentId) =>
    singletonLabels.contains(componentId)
  }
  .join(urbanGraph.vertices)
  .map { case (id, (componentId, attributes)) =>
    (id, attributes._1, attributes._2, componentId)
  }
  .collect()
  .sortBy(_._1)

println("Singleton components: " + singletonVertices.length)

singletonVertices.foreach { row =>
  println(
    s"Zone ID: ${row._1} | Zone: ${row._2} | Borough: ${row._3} | Component: ${row._4}"
  )
}

// 7. VALIDATION

println("\n6. CONNECTIVITY VALIDATION")

val actualVertices = connectedGraph.vertices.count()
val totalComponentVertices = componentSizes.map(_._2).sum

println("Expected vertices: 265")
println("Actual vertices: " + actualVertices)
println("Vertices across components: " + totalComponentVertices)
println("Expected components from recorded results: 4")
println("Actual components: " + componentSizes.length)

if (
  actualVertices == 265 &&
  totalComponentVertices == 265 &&
  componentSizes.length == 4
) {
  println("PASS: Connected components validation successful")
} else {
  println("WARNING: Results differ from previously recorded component results")
}

println("\n========================================")
println("CONNECTED COMPONENTS ANALYSIS COMPLETE")
println("========================================")
