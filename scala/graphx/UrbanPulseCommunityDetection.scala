
import org.apache.spark.graphx._
import org.apache.spark.graphx.lib.LabelPropagation

// ================================================
// URBANPULSE
// PHASE 5: COMMUNITY DETECTION USING GRAPHX LPA
// ================================================

println("\n========== URBANPULSE ==========")
println("PHASE 5: COMMUNITY DETECTION")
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

// 4. RUN LABEL PROPAGATION

println("\n3. RUNNING LABEL PROPAGATION")
println("Maximum iterations: 10")

val communityGraph = LabelPropagation.run(urbanGraph, 10)

// 5. CALCULATE COMMUNITY SIZES

println("\n4. COMMUNITY SIZE ANALYSIS")

val communitySizes = communityGraph.vertices
  .map { case (vertexId, communityId) =>
    (communityId, 1L)
  }
  .reduceByKey(_ + _)
  .sortBy(_._2, ascending = false)
  .collect()

val communityCount = communitySizes.length

println("Total communities detected: " + communityCount)

communitySizes.zipWithIndex.foreach {
  case ((communityId, size), index) =>
    println(
      s"Community ${index + 1} | Label: $communityId | Vertices: $size"
    )
}

// 6. IDENTIFY SINGLETON COMMUNITIES

println("\n5. SINGLETON COMMUNITY ANALYSIS")

val singletonLabels = communitySizes
  .filter(_._2 == 1L)
  .map(_._1)
  .toSet

val singletonVertices = communityGraph.vertices
  .filter { case (_, communityId) =>
    singletonLabels.contains(communityId)
  }
  .join(urbanGraph.vertices)
  .map { case (id, (communityId, attributes)) =>
    (id, attributes._1, attributes._2, communityId)
  }
  .collect()
  .sortBy(_._1)

println("Singleton communities: " + singletonVertices.length)

singletonVertices.foreach { row =>
  println(
    s"Zone ID: ${row._1} | Zone: ${row._2} | Borough: ${row._3} | Community: ${row._4}"
  )
}

// 7. COMMUNITY VALIDATION

println("\n6. COMMUNITY VALIDATION")

val totalCommunityVertices = communitySizes.map(_._2).sum

println("Expected vertices: 265")
println("Actual vertices: " + communityGraph.vertices.count())
println("Vertices across communities: " + totalCommunityVertices)
println("Expected communities from recorded results: 4")
println("Actual communities: " + communityCount)

if (
  communityGraph.vertices.count() == 265 &&
  totalCommunityVertices == 265 &&
  communityCount == 4
) {
  println("PASS: Community detection validation successful")
} else {
  println("WARNING: Results differ from the previously recorded community results")
}

println("\n====================================")
println("COMMUNITY DETECTION COMPLETE")
println("====================================")
