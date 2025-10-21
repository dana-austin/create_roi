imageData = getCurrentImageData()

createAnnotationsFromPixelClassifier("/ix/jkofler/drj21/WMH Master Folder/classifiers/pixel_classifiers/TissueDetection_PLP1PDGFRB_v2.json", 3000000.0, 1000000.0, "SPLIT", "DELETE_EXISTING")

def wg = getAnnotationObjects()
print "Annotation objects selected"

def directory = buildFilePath("/ix/jkofler/drj21/WMH Master Folder/PLP1PDGFRB_analysis/tissue_annotations")
name = imageData.getServer().getMetadata().getName()
strip = GeneralTools.stripExtension(name)
def path = buildFilePath(directory, strip + "_tissue.geojson")
print "File path established"


//Export PLP annotation objects
exportObjectsToGeoJson(wg, path, "PRETTY_JSON", "FEATURE_COLLECTION")
print "WG Annotations exported as geojson"

removeObjects(wg, true)

print "Annotations Objects Cleared"

print "Done!"