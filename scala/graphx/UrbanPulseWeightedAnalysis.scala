
import org.apache.spark.graphx._
import org.apache.spark.sql.functions._

// ============================================
// URBANPULSE
// PHASE 5: WEIGHTED NETWORK ANALYSIS
// ============================================

println("\n========== URBANPULSE ==========")
println("PHASE 5: WEIGHTED NETWORK ANALYSIS")
println("====================================")

// 1. LOAD GRAPH DATA

val vertexDF = spark.read.parquet("dataset/processed/graphx/vertices")
val edgeDF = spark.read.parquet("dataset/processed/graphx/edges")

val verticesRDD = vertexDF.rdd.map(row => (row.getAs[Long]("id"), (row.getAs[String]("zone_name"), row.getAs[String]("borough"), row.getAs[String]("service_zone"))))

val edgesRDD = edgeDF.rdd.map(row => Edge(row.getAs[Long]("src"), row.getAs[Long]("dst"), (row.getAs[Long]("trip_count"), row.getAs[Double]("average_distance"), row.getAs[Double]("average_duration"), row.getAs[Double]("average_trip_amount"))))

val urbanGraph = Graph(verticesRDD, edgesRDD)

println("\n1. GRAPH LOADED")
println(s"Vertices: ${urbanGraph.numVertices}")
println(s"Edges: ${urbanGraph.numEdges}")

// 2. TOTAL TRIP VOLUME

val totalTripVolume = urbanGraph.edges.map(_.attr._1).sum()

println("\n2. TOTAL TRIP VOLUME")
println(s"Total trips represented by graph edges: $totalTripVolume")

// 3. TOP 10 BUSIEST ROUTES

println("\n3. TOP 10 BUSIEST ORIGIN-DESTINATION ROUTES")

val busiestRoutes = urbanGraph.triplets.map(t => (t.srcId, t.srcAttr._1, t.dstId, t.dstAttr._1, t.attr._1, t.attr._2, t.attr._3, t.attr._4)).sortBy(_._5, ascending = false).take(10)

busiestRoutes.foreach(row => println(f"${row._2} (${row._1}) -> ${row._4} (${row._3}) | Trips: ${row._5} | Avg Distance: ${row._6}%.2f miles | Avg Duration: ${row._7}%.2f min | Avg Amount: $$${row._8}%.2f"))

// 4. WEIGHTED OUTGOING TRIP VOLUME

println("\n4. TOP 10 ZONES BY OUTGOING TRIP VOLUME")

val outgoingTripVolume = urbanGraph.aggregateMessages[Long](ctx => { ctx.sendToSrc(ctx.attr._1) }, _ + _)

val topOutgoingVolume = outgoingTripVolume.join(urbanGraph.vertices).map { case (id, (trips, attributes)) => (id, attributes._1, attributes._2, trips) }.sortBy(_._4, ascending = false).take(10)

topOutgoingVolume.foreach(row => println(s"Zone: ${row._2} (${row._1}) | Borough: ${row._3} | Outgoing Trips: ${row._4}"))

// 5. WEIGHTED INCOMING TRIP VOLUME

println("\n5. TOP 10 ZONES BY INCOMING TRIP VOLUME")

val incomingTripVolume = urbanGraph.aggregateMessages[Long](ctx => { ctx.sendToDst(ctx.attr._1) }, _ + _)

val topIncomingVolume = incomingTripVolume.join(urbanGraph.vertices).map { case (id, (trips, attributes)) => (id, attributes._1, attributes._2, trips) }.sortBy(_._4, ascending = false).take(10)

topIncomingVolume.foreach(row => println(s"Zone: ${row._2} (${row._1}) | Borough: ${row._3} | Incoming Trips: ${row._4}"))

// 6. WEIGHTED VOLUME VALIDATION

println("\n6. WEIGHTED VOLUME VALIDATION")

val outgoingTotal = outgoingTripVolume.map(_._2).sum()
val incomingTotal = incomingTripVolume.map(_._2).sum()

println(s"Total edge trip volume: $totalTripVolume")
println(s"Total outgoing trip volume: $outgoingTotal")
println(s"Total incoming trip volume: $incomingTotal")

if (totalTripVolume == outgoingTotal && totalTripVolume == incomingTotal) {
    println("PASS: Weighted trip volumes are consistent")
} else {
    println("FAIL: Weighted trip volume mismatch")
}

println("\n====================================")
println("WEIGHTED NETWORK ANALYSIS COMPLETE")
println("====================================")
